"""MinkUNet-style sparse networks on spconv: denoiser, condition encoder, refiner.

All sparse tensors share one fixed voxel origin, so coordinates of different tensors
(noisy scene and conditional scan) are directly comparable for the closest-point matching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import spconv.pytorch as spconv
import torch
from torch import nn
from torch_scatter import scatter_mean

CHANNELS = [32, 32, 64, 128, 256, 256, 128, 96, 96]
HALF_EXTENT_M = 70.0


@dataclass
class PointField:
    """Points with features, voxelized into a sparse tensor.

    Attributes
    ----------
    sparse : spconv.SparseConvTensor
        Voxel tensor whose features are the mean of the point features.
    inverse : torch.Tensor
        (N,) voxel index of every point, used to slice voxel features back to points.
    """

    sparse: spconv.SparseConvTensor
    inverse: torch.Tensor


def voxelize(xyz: torch.Tensor, batch: torch.Tensor, feats: torch.Tensor, resolution: float, batch_size: int):
    """Quantize points into a sparse tensor with average-pooled features.

    Parameters
    ----------
    xyz : torch.Tensor
        (N, 3) point coordinates in metres, used for the voxel index only.
    batch : torch.Tensor
        (N,) batch index of every point.
    feats : torch.Tensor
        (N, C) point features.
    resolution : float
        Voxel size in metres.
    batch_size : int
        Number of samples in the batch.

    Returns
    -------
    PointField
        The sparse tensor and the point-to-voxel mapping.
    """
    offset = int(math.ceil(HALF_EXTENT_M / resolution))
    idx = torch.floor(xyz / resolution).long().clamp(-offset, offset - 1) + offset
    keys = torch.cat([batch[:, None].long(), idx], 1)
    uniq, inverse = torch.unique(keys, dim=0, return_inverse=True)
    vox_feats = scatter_mean(feats, inverse, dim=0, dim_size=len(uniq))
    sparse = spconv.SparseConvTensor(vox_feats, uniq.int(), [2 * offset] * 3, batch_size)
    return PointField(sparse, inverse)


def _bn_relu(channels: int) -> list[nn.Module]:
    return [nn.BatchNorm1d(channels), nn.ReLU(inplace=True)]


class ResidualBlock(spconv.SparseModule):
    """Two submanifold 3x3x3 convolutions with a residual connection."""

    def __init__(self, inc: int, outc: int, key: str) -> None:
        super().__init__()
        self.net = spconv.SparseSequential(
            spconv.SubMConv3d(inc, outc, 3, bias=False, indice_key=key),
            *_bn_relu(outc),
            spconv.SubMConv3d(outc, outc, 3, bias=False, indice_key=key),
            nn.BatchNorm1d(outc),
        )
        self.down = (
            None
            if inc == outc
            else spconv.SparseSequential(spconv.SubMConv3d(inc, outc, 1, bias=False), nn.BatchNorm1d(outc))
        )

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        """Apply the block."""
        identity = x if self.down is None else self.down(x)
        out = self.net(x)
        return out.replace_feature(torch.relu(out.features + identity.features))


def _down_stage(inc: int, mid: int, outc: int, level: int) -> spconv.SparseSequential:
    return spconv.SparseSequential(
        spconv.SparseConv3d(inc, mid, 2, 2, bias=False, indice_key=f"down{level}"),
        *_bn_relu(mid),
        ResidualBlock(mid, outc, f"subm{level}"),
        ResidualBlock(outc, outc, f"subm{level}"),
    )


def _stem(inc: int, outc: int) -> spconv.SparseSequential:
    return spconv.SparseSequential(
        spconv.SubMConv3d(inc, outc, 3, bias=False, indice_key="subm0"),
        *_bn_relu(outc),
        spconv.SubMConv3d(outc, outc, 3, bias=False, indice_key="subm0"),
        *_bn_relu(outc),
    )


class UpStage(nn.Module):
    """Inverse convolution back to the skip level, concat, then two residual blocks."""

    def __init__(self, inc: int, skipc: int, outc: int, level: int) -> None:
        super().__init__()
        self.up = spconv.SparseSequential(
            spconv.SparseInverseConv3d(inc, outc, 2, bias=False, indice_key=f"down{level}"),
            *_bn_relu(outc),
        )
        self.fuse = spconv.SparseSequential(
            ResidualBlock(outc + skipc, outc, f"subm{level - 1}"),
            ResidualBlock(outc, outc, f"subm{level - 1}"),
        )

    def forward(self, x: spconv.SparseConvTensor, skip: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        """Upsample ``x`` onto the coordinates of ``skip`` and fuse."""
        y = self.up(x)
        y = y.replace_feature(torch.cat([y.features, skip.features], 1))
        return self.fuse(y)


class SparseEncoder(nn.Module):
    """Stem and four stride-2 stages."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        cs = CHANNELS
        self.stem = _stem(in_channels, cs[0])
        self.stages = nn.ModuleList(
            [
                _down_stage(cs[0], cs[0], cs[1], 1),
                _down_stage(cs[1], cs[1], cs[2], 2),
                _down_stage(cs[2], cs[2], cs[3], 3),
                _down_stage(cs[3], cs[3], cs[4], 4),
            ]
        )

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        """Return the stride-16 feature tensor."""
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return x


COND_STRIDE = 16


def _cell_keys(indices: torch.Tensor, factor: int) -> torch.Tensor:
    """Hash (batch, coarse cell) of voxel indices coarsened by ``factor``."""
    cells = indices[:, 1:].long() // factor
    side = 1 << 12
    return ((indices[:, 0].long() * side + cells[:, 0]) * side + cells[:, 1]) * side + cells[:, 2]


@torch.no_grad()
def _batched_nearest(query_idx: torch.Tensor, ref_idx: torch.Tensor) -> torch.Tensor:
    """Nearest ``ref_idx`` row (same batch) for every ``query_idx`` row of (b, x, y, z) indices."""
    out = torch.zeros(len(query_idx), dtype=torch.long, device=query_idx.device)
    for b in torch.unique(query_idx[:, 0]):
        q_sel = torch.nonzero(query_idx[:, 0] == b).squeeze(1)
        r_sel = torch.nonzero(ref_idx[:, 0] == b).squeeze(1)
        out[q_sel] = r_sel[nearest_index(query_idx[q_sel, 1:], ref_idx[r_sel, 1:])]
    return out


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def nearest_index(query: torch.Tensor, ref: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Index of the closest ``ref`` row for every ``query`` row (in fp32: squared indices overflow fp16)."""
    query, ref = query.float(), ref.float()
    ref_sq = (ref * ref).sum(1)
    out = torch.empty(len(query), dtype=torch.long, device=query.device)
    for start in range(0, len(query), chunk):
        q = query[start : start + chunk]
        out[start : start + chunk] = (ref_sq[None] - 2.0 * q @ ref.T).argmin(1)
    return out


class ConditionMatcher:
    """Closest-point lookup from any denoiser level to the stride-16 condition voxels.

    The nearest condition voxel is searched once per stride-16 cell of the noisy scene;
    every voxel of a finer level inherits the match of its parent cell.
    """

    def __init__(self, base: spconv.SparseConvTensor, cond: spconv.SparseConvTensor) -> None:
        keys = _cell_keys(base.indices, COND_STRIDE)
        self.cell_keys, first = torch.unique(keys, return_inverse=True)
        cell_idx = torch.zeros(len(self.cell_keys), 4, dtype=torch.long, device=keys.device)
        cell_idx[first] = torch.cat([base.indices[:, :1].long(), base.indices[:, 1:].long() // COND_STRIDE], 1)
        self.cell_match = _batched_nearest(cell_idx, cond.indices.long())

    def __call__(self, x: spconv.SparseConvTensor, stride: int) -> torch.Tensor:
        """Return the condition voxel index for every voxel of ``x`` (at ``stride``)."""
        keys = _cell_keys(x.indices, COND_STRIDE // stride)
        return self.cell_match[torch.searchsorted(self.cell_keys, keys)]


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of diffusion steps."""
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
    emb = t.float()[:, None] * freq[None]
    return torch.cat([emb.sin(), emb.cos()], 1)


def _mlp(inc: int, hidden: int, outc: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inc, hidden), nn.LeakyReLU(0.1, inplace=True), nn.Linear(hidden, outc))


class FusionLayer(nn.Module):
    """Fuse the matched condition feature and the step embedding into a feature weight."""

    def __init__(
        self,
        out_channels: int,
        cond_channels: int = CHANNELS[4],
        embed_dim: int = CHANNELS[-1],
        hidden: int | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        hidden = hidden or cond_channels
        self.normalize = normalize
        self.cond = _mlp(cond_channels, cond_channels, cond_channels)
        self.temb = _mlp(embed_dim, embed_dim, cond_channels)
        # First layer of MLP(concat(c, t)) split into its c and t parts, so the wide
        # per-voxel input never materializes; mathematically identical.
        self.weight_c = nn.Linear(cond_channels, hidden)
        self.weight_t = nn.Linear(cond_channels, hidden, bias=False)
        self.weight_out = nn.Sequential(nn.LeakyReLU(0.1), nn.Linear(hidden, out_channels))

    def forward(
        self,
        x: spconv.SparseConvTensor,
        match: torch.Tensor,
        cond: spconv.SparseConvTensor,
        temb: torch.Tensor,
    ) -> spconv.SparseConvTensor:
        """Return ``x`` multiplied element-wise by the fused weight W'."""
        # The MLPs have no normalization and their outputs outgrow fp16 during training.
        with torch.autocast("cuda", enabled=False):
            return self._fuse(x, match, cond.features.float(), temb.float())

    def _fuse(
        self, x: spconv.SparseConvTensor, match: torch.Tensor, cond_feats: torch.Tensor, temb: torch.Tensor
    ) -> spconv.SparseConvTensor:
        c = self.weight_c(self.cond(cond_feats))
        t = self.weight_t(self.temb(temb))
        # One-hot matmul instead of t[batch]: its backward is a GEMM rather than a
        # heavily contended scatter onto B rows.
        onehot = nn.functional.one_hot(x.indices[:, 0].long(), len(t)).to(t.dtype)
        h = c.index_select(0, match) + onehot @ t
        out = x.features.float() * self.weight_out(h)
        if not self.normalize:
            return x.replace_feature(out.to(x.features.dtype))
        # Every fusion feeds a bias-free convolution followed by BatchNorm, which is
        # invariant to a positive scalar rescale; normalizing keeps fp16 in range.
        rms = out.detach().pow(2).mean().sqrt().clamp_min(1e-6)
        return x.replace_feature((out / rms).to(x.features.dtype))


class Denoiser(nn.Module):
    """MinkUNet denoiser with condition/step fusion layers between blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        cs = CHANNELS
        self.embed_dim = cs[-1]
        self.stem = _stem(in_channels, cs[0])
        self.down = nn.ModuleList(
            [
                _down_stage(cs[0], cs[0], cs[1], 1),
                _down_stage(cs[1], cs[1], cs[2], 2),
                _down_stage(cs[2], cs[2], cs[3], 3),
                _down_stage(cs[3], cs[3], cs[4], 4),
            ]
        )
        self.up = nn.ModuleList(
            [
                UpStage(cs[4], cs[3], cs[5], 4),
                UpStage(cs[5], cs[2], cs[6], 3),
                UpStage(cs[6], cs[1], cs[7], 2),
                UpStage(cs[7], cs[0], cs[8], 1),
            ]
        )
        self.fuse_down = nn.ModuleList([FusionLayer(c) for c in (cs[0], cs[1], cs[2], cs[3])])
        self.fuse_up = nn.ModuleList([FusionLayer(c) for c in (cs[4], cs[5], cs[6], cs[7])])
        self.head = _mlp(cs[8], 64, out_channels)

    def forward(self, field: PointField, cond: spconv.SparseConvTensor, t: torch.Tensor) -> torch.Tensor:
        """Predict per-point noise.

        Parameters
        ----------
        field : PointField
            Voxelized noisy scene.
        cond : spconv.SparseConvTensor
            Stride-16 features of the conditional scan.
        t : torch.Tensor
            (B,) diffusion steps.

        Returns
        -------
        torch.Tensor
            (N, out_channels) noise estimate for every point of ``field``.
        """
        temb = timestep_embedding(t, self.embed_dim)
        matcher = ConditionMatcher(field.sparse, cond)
        x = self.stem(field.sparse)
        skips = []
        for level, (fuse, stage) in enumerate(zip(self.fuse_down, self.down)):
            skips.append(x)
            x = stage(fuse(x, matcher(x, 2**level), cond, temb))
        for level, (fuse, stage) in enumerate(zip(self.fuse_up, self.up)):
            x = stage(fuse(x, matcher(x, 2 ** (4 - level)), cond, temb), skips[3 - level])
        return self.head(x.features.index_select(0, field.inverse))


class Refiner(nn.Module):
    """Plain MinkUNet predicting ``k`` bounded offsets per point."""

    def __init__(self, in_channels: int, up_factor: int) -> None:
        super().__init__()
        cs = CHANNELS
        self.up_factor = up_factor
        self.encoder = SparseEncoder(in_channels)
        self.up = nn.ModuleList(
            [
                UpStage(cs[4], cs[3], cs[5], 4),
                UpStage(cs[5], cs[2], cs[6], 3),
                UpStage(cs[6], cs[1], cs[7], 2),
                UpStage(cs[7], cs[0], cs[8], 1),
            ]
        )
        self.head = nn.Sequential(_mlp(cs[8], 64, 3 * up_factor), nn.Tanh())

    def forward(self, field: PointField) -> torch.Tensor:
        """Return (N, k, 3) offsets."""
        x = self.encoder.stem(field.sparse)
        skips = []
        for stage in self.encoder.stages:
            skips.append(x)
            x = stage(x)
        for level, stage in enumerate(self.up):
            x = stage(x, skips[3 - level])
        return self.head(x.features.index_select(0, field.inverse)).view(-1, self.up_factor, 3)
