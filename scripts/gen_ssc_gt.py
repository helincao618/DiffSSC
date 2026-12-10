"""Generate front/rear SSC voxel ground truth for the panoramic evaluation.

Follows the SemanticKITTI recipe and mirrors it for the rear half:

labels  static points of the scans in a window (front: future scans, as in the
        official ground truth; rear: past scans), plus every point of the frame
        itself (moving objects only from that frame), majority-voted per voxel.
invalid empty voxels occluded, i.e. whose line of sight is blocked by an occupied
        voxel, from every sensor position of the window.

With ``--validate`` the front half is compared with the official v1.1 ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from diffssc.common import CACHE_ROOT, GRID_SHAPE, load_poses, num_frames, read_labels, read_scan, read_ssc_gt
from diffssc.voxelize import HALVES, occupancy_grid, update_visible, vote_grid

MIN_RANGE = 2.5


class ScanCache:
    """Keep the scans of the current window in memory, already in the world frame."""

    def __init__(self, seq: str, poses: np.ndarray) -> None:
        self.seq = seq
        self.poses = poses
        self.scans: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get(self, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (world xyz, learning label, is_moving) of a scan."""
        if frame not in self.scans:
            scan = read_scan(self.seq, frame)[:, :3]
            raw, lab = read_labels(self.seq, frame)
            keep = np.linalg.norm(scan, axis=1) > MIN_RANGE
            scan, raw, lab = scan[keep], raw[keep], lab[keep]
            world = scan @ self.poses[frame][:3, :3].T + self.poses[frame][:3, 3]
            self.scans[frame] = (world.astype(np.float32), lab, raw >= 252)
        return self.scans[frame]

    def evict(self, keep: set[int]) -> None:
        """Drop scans outside the given frame set."""
        for frame in list(self.scans):
            if frame not in keep:
                del self.scans[frame]


def half_window(frame: int, half: str, n_frames: int, window: int) -> range:
    """Scans aggregated for a half: future scans for the front, past scans for the rear."""
    if half == "front":
        return range(frame, min(n_frames, frame + window + 1))
    return range(max(0, frame - window), frame + 1)


def generate_half(cache: ScanCache, frame: int, half: str, frames: range, args, device: torch.device):
    """Return (labels, invalid) grids of one half."""
    world_to_local = np.linalg.inv(cache.poses[frame])
    rot, trans = world_to_local[:3, :3], world_to_local[:3, 3]
    pts, labs = [], []
    for j in frames:
        world, lab, moving = cache.get(j)
        keep = np.ones(len(lab), bool) if j == frame else ~moving
        pts.append(world[keep] @ rot.T + trans)
        labs.append(lab[keep])
    pts = np.concatenate(pts)
    labels = vote_grid(pts, np.concatenate(labs), half)

    occupied = torch.as_tensor(occupancy_grid(pts, half), device=device)
    visible = torch.zeros_like(occupied)
    for j in sorted(set(frames[:: args.origin_stride]) | {frame}):
        origin = rot @ cache.poses[j][:3, 3] + trans
        update_visible(visible, occupied, torch.as_tensor(origin, dtype=torch.float32, device=device), half)
    invalid = (~visible).cpu().numpy().reshape(GRID_SHAPE).astype(np.uint8)
    # As in the official ground truth, labelled voxels are always valid: grazing rays
    # to a surface voxel pass through its occupied neighbours and would mark it occluded.
    invalid[labels > 0] = 0
    return labels, invalid


def compare_with_official(seq: str, frame: int, label_mine: np.ndarray, invalid_mine: np.ndarray) -> dict[str, float]:
    """Compare a generated front half with the official ground truth."""
    label, invalid = read_ssc_gt(seq, frame)
    valid = invalid == 0
    occ_off = (label > 0) & valid
    occ_mine = (label_mine > 0) & valid
    both = occ_off & occ_mine
    return {
        "occ_iou": both.sum() / max((occ_off | occ_mine).sum(), 1),
        "sem_agree": (label[both] == label_mine[both]).mean() if both.any() else 0.0,
        "invalid_agree": (invalid == invalid_mine).mean(),
        "invalid_frac_official": invalid.mean(),
        "invalid_frac_mine": invalid_mine.mean(),
    }


def main() -> None:
    """Run the generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="08")
    parser.add_argument("--window", type=int, default=70)
    parser.add_argument("--origin_stride", type=int, default=5)
    parser.add_argument("--frames", type=int, nargs="*", help="explicit frame ids (default: every 5th)")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--out", type=Path, default=CACHE_ROOT / "ssc_gt")
    args = parser.parse_args()

    device = torch.device("cuda")
    poses = load_poses(args.seq)
    n_frames = num_frames(args.seq)
    frames = args.frames or list(range(0, n_frames, 5))
    cache = ScanCache(args.seq, poses)
    out_dir = args.out / args.seq
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = []
    for frame in tqdm(frames):
        out_path = out_dir / f"{frame:06d}.npz"
        if out_path.exists() and not args.validate:
            continue
        cache.evict(set(range(frame - args.window, frame + args.window + 1)))
        halves = HALVES[:1] if args.validate else HALVES
        grids = {}
        for h in halves:
            grids[f"label_{h}"], grids[f"invalid_{h}"] = generate_half(
                cache, frame, h, half_window(frame, h, n_frames, args.window), args, device
            )
        if args.validate:
            stats.append(compare_with_official(args.seq, frame, grids["label_front"], grids["invalid_front"]))
            continue
        np.savez_compressed(out_path, **{k: (np.packbits(v) if k.startswith("invalid") else v) for k, v in grids.items()})
    if stats:
        summary = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
        print(json.dumps({"window": args.window, "origin_stride": args.origin_stride, **summary}))


if __name__ == "__main__":
    main()
