"""Build per-scan training/evaluation samples.

Each sample holds the conditional input (spatially uniform subsample of the raw scan with
Cylinder3D class probabilities) and the target (static map points within the
generation sphere plus the moving points of the scan itself, with labels).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch_pointcloud as tp
from tqdm import tqdm

from diffssc.common import CACHE_ROOT, NUM_CLASSES, load_poses, num_frames, read_labels, read_scan

RADIUS_M = 60.0
MIN_RANGE_M = 3.5
MIN_Z_M = -4.0
N_PART = 18_000
N_GT_STORE = 300_000
VIEW_CELL_M = 10.0

FRAME_STEP = {"08": 5, "09": 10, "10": 10}


class Segmenter:
    """Pretrained Cylinder3D returning per-point class probabilities over the 19 classes."""

    def __init__(self, device: torch.device) -> None:
        self.model = tp.create_model("cylinder3d.semantickitti.xinge-zhu", pretrained=True).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, scan: np.ndarray) -> torch.Tensor:
        """Return (N, 19) softmax probabilities for a raw (N, 4) scan."""
        pts = torch.as_tensor(scan, device=self.device)
        batch = torch.zeros(len(pts), dtype=torch.long, device=self.device)
        logits = self.model(pts[:, 3:4], pts[:, :3], batch)
        return torch.softmax(logits.float(), 1)


def uniform_subsample(xyz: torch.Tensor, n: int, iters: int = 14) -> torch.Tensor:
    """Indices of ~uniformly spread points: one random point per voxel of an adaptive size.

    A fast stand-in for farthest point sampling: the voxel size is bisected until the
    number of occupied voxels just exceeds ``n``, then surplus voxels are dropped at random.
    """
    perm = torch.randperm(len(xyz), device=xyz.device)
    pts = xyz[perm]
    lo, hi = 0.01, 10.0
    for _ in range(iters):
        size = (lo * hi) ** 0.5
        count = len(torch.unique(torch.floor(pts / size).long(), dim=0))
        lo, hi = (size, hi) if count >= n else (lo, size)
    _, inverse = torch.unique(torch.floor(pts / lo).long(), dim=0, return_inverse=True)
    first = torch.full((int(inverse.max()) + 1,), len(pts), device=xyz.device).scatter_reduce(
        0, inverse, torch.arange(len(pts), device=xyz.device), reduce="amin"
    )
    keep = first[torch.randperm(len(first), device=xyz.device)[:n]]
    return perm[keep]


def _input_mask(xyz: torch.Tensor) -> torch.Tensor:
    dist = xyz.norm(dim=1)
    return (dist > MIN_RANGE_M) & (dist < RADIUS_M) & (xyz[:, 2] > MIN_Z_M)


def _view_cells(xyz: torch.Tensor) -> torch.Tensor:
    cell = torch.floor(xyz / VIEW_CELL_M).long() + 64
    return (cell[:, 0] * 128 + cell[:, 1]) * 128 + cell[:, 2]


def build_target(
    pose: torch.Tensor,
    gt_map: tuple[torch.Tensor, torch.Tensor],
    xyz: torch.Tensor,
    raw: torch.Tensor,
    lab: torch.Tensor,
    n_store: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target points of one scan: static map points plus the scan's moving points.

    Parameters
    ----------
    pose : torch.Tensor
        (4, 4) float64 scan-to-world pose.
    gt_map : tuple[torch.Tensor, torch.Tensor]
        World-frame map xyz and learning labels in 1..19.
    xyz, raw, lab : torch.Tensor
        Scan xyz, raw labels and learning labels.
    n_store : int
        Random subset size if more target points are available.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Scan-frame target xyz and learning labels in 1..19.
    """
    keep = _input_mask(xyz)
    map_xyz, map_lab = gt_map
    near = (map_xyz - pose[:3, 3].float()).norm(dim=1) < RADIUS_M
    world_to_local = torch.linalg.inv(pose).float()
    gt_xyz = map_xyz[near] @ world_to_local[:3, :3].T + world_to_local[:3, 3]
    gt_lab = map_lab[near]
    moving = keep & (raw >= 252) & (lab > 0)
    gt_xyz = torch.cat([gt_xyz, xyz[moving]])
    gt_lab = torch.cat([gt_lab, lab[moving]])
    in_z = gt_xyz[:, 2] > MIN_Z_M
    gt_xyz, gt_lab = gt_xyz[in_z], gt_lab[in_z]
    in_view = torch.isin(_view_cells(gt_xyz), torch.unique(_view_cells(xyz[keep])))
    gt_xyz, gt_lab = gt_xyz[in_view], gt_lab[in_view]
    if len(gt_xyz) > n_store:
        sel = torch.randperm(len(gt_xyz), device=xyz.device)[:n_store]
        gt_xyz, gt_lab = gt_xyz[sel], gt_lab[sel]
    return gt_xyz, gt_lab


def build_sample(seq: str, frame: int, pose: torch.Tensor, gt_map: tuple[torch.Tensor, torch.Tensor], seg: Segmenter):
    """Assemble one sample and the point-wise confusion of the segmenter."""
    device = seg.device
    scan = read_scan(seq, frame)
    raw, lab = read_labels(seq, frame)
    probs = seg(scan)
    xyz = torch.as_tensor(scan[:, :3], device=device)
    raw = torch.as_tensor(raw.astype(np.int64), device=device)
    lab = torch.as_tensor(lab.astype(np.int64), device=device)

    valid = lab > 0
    conf = torch.bincount((lab[valid] - 1) * NUM_CLASSES + probs[valid].argmax(1), minlength=NUM_CLASSES**2)

    keep = _input_mask(xyz)
    part_xyz, part_prob = xyz[keep], probs[keep]
    if len(part_xyz) > N_PART:
        sel = uniform_subsample(part_xyz, N_PART)
        part_sel_xyz, part_sel_prob = part_xyz[sel], part_prob[sel]
    else:
        part_sel_xyz, part_sel_prob = part_xyz, part_prob

    gt_xyz, gt_lab = build_target(pose, gt_map, xyz, raw, lab, N_GT_STORE)
    sample = {
        "part_xyz": part_sel_xyz.cpu().numpy().astype(np.float32),
        "part_prob": part_sel_prob.cpu().numpy().astype(np.float16),
        "gt_xyz": gt_xyz.cpu().numpy().astype(np.float32),
        "gt_label": (gt_lab - 1).cpu().numpy().astype(np.uint8),
    }
    return sample, conf


def main() -> None:
    """Build samples for the requested sequences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seqs", nargs="+", default=[f"{i:02d}" for i in range(11)])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    seg = Segmenter(device)
    report = {}
    for seq in args.seqs:
        out_dir = CACHE_ROOT / "samples" / seq
        out_dir.mkdir(parents=True, exist_ok=True)
        gt = np.load(CACHE_ROOT / "maps" / f"{seq}.npz")
        gt_map = (torch.as_tensor(gt["xyz"], device=device), torch.as_tensor(gt["label"].astype(np.int64), device=device))
        poses = torch.as_tensor(load_poses(seq), dtype=torch.float64, device=device)
        conf = torch.zeros(NUM_CLASSES**2, dtype=torch.long, device=device)
        for frame in tqdm(range(0, num_frames(seq), FRAME_STEP.get(seq, 1)), desc=f"samples {seq}"):
            path = out_dir / f"{frame:06d}.npz"
            if path.exists() and not args.overwrite:
                continue
            sample, frame_conf = build_sample(seq, frame, poses[frame], gt_map, seg)
            conf += frame_conf
            np.savez(path, **sample)
        mat = conf.view(NUM_CLASSES, NUM_CLASSES).double()
        iou = mat.diag() / (mat.sum(0) + mat.sum(1) - mat.diag()).clamp(min=1)
        report[seq] = float(iou[mat.sum(1) > 0].mean() * 100)
        print(f"seq {seq}: Cylinder3D point mIoU {report[seq]:.2f}")
    (CACHE_ROOT / "samples").mkdir(parents=True, exist_ok=True)
    (CACHE_ROOT / "samples" / f"segmentation_miou_{'_'.join(args.seqs)}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
