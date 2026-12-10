"""Voxelization in the SemanticKITTI SSC volume, for the front and the rear half.

The rear half is the front volume rotated by 180 degrees about the z axis, which is
how the panoramic volume is built from two SemanticKITTI volumes.
"""

from __future__ import annotations

import numpy as np
import torch

from diffssc.common import FRONT_MIN, GRID_SHAPE, NUM_CLASSES, VOXEL_SIZE

HALVES = ("front", "rear")


def to_half_frame(points: np.ndarray | torch.Tensor, half: str):
    """Express velodyne-frame xyz in the frame of the given half (rear: rotate by pi)."""
    if half == "front":
        return points
    out = points.clone() if isinstance(points, torch.Tensor) else points.copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def voxel_indices(points: np.ndarray, half: str) -> tuple[np.ndarray, np.ndarray]:
    """Return integer voxel indices of points inside the half volume and the inside mask."""
    pts = to_half_frame(points[:, :3], half)
    idx = np.floor((pts - FRONT_MIN) / VOXEL_SIZE).astype(np.int64)
    inside = np.all((idx >= 0) & (idx < np.array(GRID_SHAPE)), axis=1)
    return idx[inside], inside


def vote_grid(points: np.ndarray, labels: np.ndarray, half: str, min_count: int = 1) -> np.ndarray:
    """Voxelize labelled points by majority vote.

    Parameters
    ----------
    points : np.ndarray
        (N, 3) xyz in the velodyne frame.
    labels : np.ndarray
        (N,) learning labels in 1..19; label 0 points are ignored.
    half : str
        ``"front"`` or ``"rear"``.
    min_count : int
        Voxels hit by fewer points stay empty (suppresses isolated outliers of dense
        multi-sample predictions).

    Returns
    -------
    np.ndarray
        (256, 256, 32) uint8 grid with 0 for empty voxels.
    """
    keep = labels > 0
    idx, inside = voxel_indices(points[keep], half)
    lab = labels[keep][inside].astype(np.int64)
    grid = np.zeros(GRID_SHAPE, dtype=np.uint8)
    if len(idx) == 0:
        return grid
    flat = np.ravel_multi_index(idx.T, GRID_SHAPE)
    n_vox = int(np.prod(GRID_SHAPE))
    counts = np.bincount(flat * (NUM_CLASSES + 1) + lab, minlength=n_vox * (NUM_CLASSES + 1))
    counts = counts.reshape(n_vox, NUM_CLASSES + 1)
    occupied = counts.sum(1) >= max(min_count, 1)
    best = counts.argmax(1).astype(np.uint8)
    grid.reshape(-1)[occupied] = best[occupied]
    return grid


def occupancy_grid(points: np.ndarray, half: str) -> np.ndarray:
    """Flat bool grid of voxels containing at least one point (any label)."""
    idx, _ = voxel_indices(points, half)
    occ = np.zeros(int(np.prod(GRID_SHAPE)), dtype=bool)
    occ[np.ravel_multi_index(idx.T, GRID_SHAPE)] = True
    return occ


@torch.no_grad()
def update_visible(
    visible: torch.Tensor,
    occupied: torch.Tensor,
    origin: torch.Tensor,
    half: str,
    *,
    step: float = 0.1,
    chunk_voxels: int = 8192,
) -> None:
    """Mark voxels whose line of sight from ``origin`` is not blocked by an occupied voxel.

    Parameters
    ----------
    visible : torch.Tensor
        Flat bool grid, updated in place; voxels already visible are skipped.
    occupied : torch.Tensor
        Flat bool occupancy grid of the half.
    origin : torch.Tensor
        (3,) sensor position in the velodyne frame of the evaluated scan.
    half : str
        ``"front"`` or ``"rear"``.
    step : float
        Sampling step along the line of sight in metres.
    chunk_voxels : int
        Voxels traced at once.
    """
    device = visible.device
    o = to_half_frame(origin[None], half)[0]
    lo = torch.as_tensor(FRONT_MIN, device=device, dtype=torch.float32)
    grid = torch.as_tensor(GRID_SHAPE, device=device)
    strides = torch.as_tensor([GRID_SHAPE[1] * GRID_SHAPE[2], GRID_SHAPE[2], 1], device=device)
    todo = torch.nonzero(~visible).squeeze(1)
    for start in range(0, len(todo), chunk_voxels):
        flat = todo[start : start + chunk_voxels]
        ijk = torch.stack([flat // strides[0], (flat // strides[1]) % GRID_SHAPE[1], flat % GRID_SHAPE[2]], 1)
        center = lo + (ijk.float() + 0.5) * VOXEL_SIZE
        d = center - o
        n = torch.ceil(d.norm(dim=1) / step).long().clamp(min=1)
        frac = torch.arange(1, int(n.max()), device=device, dtype=torch.float32)[None] / n[:, None]
        pts = o + frac[..., None] * d[:, None]
        idx = torch.floor((pts - lo) / VOXEL_SIZE).long()
        inside = ((idx >= 0) & (idx < grid)).all(-1) & (frac < 1.0)
        lin = (idx.clamp(min=0) * strides).sum(-1).clamp(max=occupied.numel() - 1)
        blocked = inside & occupied[lin] & (lin != flat[:, None])
        visible[flat[~blocked.any(1)]] = True

