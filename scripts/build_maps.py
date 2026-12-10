"""Aggregate the static semantic points of each sequence into a 0.1 m global map.

Moving objects (raw label >= 252), unlabeled points and points closer than 3.5 m to
the sensor are dropped; every map voxel keeps the majority label of its points.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from tqdm import tqdm

from diffssc.common import CACHE_ROOT, NUM_CLASSES, load_poses, num_frames, read_labels, read_scan

VOXEL_M = 0.1
MIN_RANGE_M = 3.5
_BITS = 19
_OFFSET = 1 << (_BITS - 1)
_LABEL_SLOTS = 32


def _encode(xyz: torch.Tensor) -> torch.Tensor:
    q = torch.floor(xyz / VOXEL_M).long() + _OFFSET
    return (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]


def _decode(key: torch.Tensor) -> torch.Tensor:
    mask = (1 << _BITS) - 1
    q = torch.stack([(key >> (2 * _BITS)) & mask, (key >> _BITS) & mask, key & mask], 1) - _OFFSET
    return (q.float() + 0.5) * VOXEL_M


def _merge(keys: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uniq, inverse = torch.unique(keys, return_inverse=True)
    return uniq, torch.zeros(len(uniq), dtype=counts.dtype, device=keys.device).index_add_(0, inverse, counts)


def build_map(seq: str, device: torch.device, chunk: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz, label) of the static semantic map of a sequence."""
    poses = torch.as_tensor(load_poses(seq), dtype=torch.float64, device=device)
    pair_keys = torch.empty(0, dtype=torch.long, device=device)
    pair_counts = torch.empty(0, dtype=torch.long, device=device)
    pending = []
    n = num_frames(seq)
    for frame in tqdm(range(n), desc=f"map {seq}"):
        scan = torch.as_tensor(read_scan(seq, frame)[:, :3], device=device)
        raw, lab = read_labels(seq, frame)
        raw = torch.as_tensor(raw.astype(np.int64), device=device)
        lab = torch.as_tensor(lab.astype(np.int64), device=device)
        keep = (raw < 252) & (lab > 0) & (scan.norm(dim=1) > MIN_RANGE_M)
        pose = poses[frame]
        world = scan[keep].double() @ pose[:3, :3].T + pose[:3, 3]
        pending.append(_encode(world.float()) * _LABEL_SLOTS + lab[keep])
        if len(pending) == chunk or frame == n - 1:
            keys = torch.cat(pending)
            pending = []
            new_keys, new_counts = _merge(keys, torch.ones_like(keys))
            pair_keys, pair_counts = _merge(torch.cat([pair_keys, new_keys]), torch.cat([pair_counts, new_counts]))

    voxel = pair_keys // _LABEL_SLOTS
    label = pair_keys % _LABEL_SLOTS
    # Majority label per voxel: sort by (voxel, count) and keep the last pair per voxel.
    by_count = torch.argsort(pair_counts)
    order = by_count[torch.argsort(voxel[by_count], stable=True)]
    voxel, label = voxel[order], label[order]
    last = torch.ones(len(voxel), dtype=torch.bool, device=device)
    last[:-1] = voxel[1:] != voxel[:-1]
    assert int(label.max()) <= NUM_CLASSES
    return _decode(voxel[last]).cpu().numpy(), label[last].to(torch.uint8).cpu().numpy()


def main() -> None:
    """Build maps for the requested sequences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seqs", nargs="+", default=[f"{i:02d}" for i in range(11)])
    args = parser.parse_args()
    out_dir = CACHE_ROOT / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    for seq in args.seqs:
        xyz, label = build_map(seq, device)
        np.savez(out_dir / f"{seq}.npz", xyz=xyz.astype(np.float32), label=label)
        print(seq, len(xyz), "map voxels")


if __name__ == "__main__":
    main()
