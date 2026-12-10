"""Dataset of precomputed samples (see ``scripts/build_samples.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from diffssc.common import CACHE_ROOT, NUM_CLASSES
from diffssc.diffusion import LOGIT_SCALE

N_GT = 180_000
N_PART = 18_000


def sample_paths(seqs: list[str]) -> list[Path]:
    """All sample files of the given sequences."""
    return [p for seq in seqs for p in sorted((CACHE_ROOT / "samples" / seq).glob("*.npz"))]


def _augment_matrix(rng: np.random.Generator) -> np.ndarray:
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    small = np.clip(rng.normal(0, 0.03, 3), -0.09, 0.09)
    rx = np.array([[1, 0, 0], [0, np.cos(small[0]), -np.sin(small[0])], [0, np.sin(small[0]), np.cos(small[0])]])
    ry = np.array([[np.cos(small[1]), 0, np.sin(small[1])], [0, 1, 0], [-np.sin(small[1]), 0, np.cos(small[1])]])
    flip = np.diag([1.0, -1.0 if rng.random() < 0.5 else 1.0, 1.0])
    return (rot @ rx @ ry @ flip * rng.uniform(0.95, 1.05)).astype(np.float32)


def load_part(path: Path, n_part: int = N_PART) -> np.ndarray:
    """Return the (n_part, 3 + C) conditional scan of a sample, repeated if it is smaller."""
    data = np.load(path)
    part = np.concatenate([data["part_xyz"], data["part_prob"].astype(np.float32) * LOGIT_SCALE], 1)
    return np.resize(part, (n_part, part.shape[1])) if len(part) < n_part else part


class DiffusionDataset(Dataset):
    """Pairs of (conditional scan, semantic ground truth) for diffusion training."""

    def __init__(
        self, seqs: list[str], *, augment: bool, n_gt: int = N_GT, seed: int = 0, gt_cache: str = "samples"
    ) -> None:
        self.paths = sample_paths(seqs)
        self.augment = augment
        self.n_gt = n_gt
        self.seed = seed
        self.gt_root = CACHE_ROOT / gt_cache

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(None if self.augment else self.seed + index)
        path = self.paths[index]
        data = np.load(self.gt_root / path.parent.name / path.name)
        part = load_part(path)
        gt_xyz, gt_label = data["gt_xyz"], data["gt_label"]
        sel = rng.choice(len(gt_xyz), self.n_gt, replace=len(gt_xyz) < self.n_gt)
        gt_sem = np.eye(NUM_CLASSES, dtype=np.float32)[gt_label[sel]] * LOGIT_SCALE
        gt = np.concatenate([gt_xyz[sel], gt_sem], 1)
        if self.augment:
            mat = _augment_matrix(rng)
            gt[:, :3] = gt[:, :3] @ mat.T
            part[:, :3] = part[:, :3] @ mat.T
        return torch.from_numpy(part), torch.from_numpy(gt)


def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Concatenate samples and attach batch indices."""
    parts, gts = zip(*batch)
    return {
        "part": torch.cat(parts),
        "part_batch": torch.cat([torch.full((len(p),), i) for i, p in enumerate(parts)]),
        "gt": torch.cat(gts),
        "gt_batch": torch.cat([torch.full((len(g),), i) for i, g in enumerate(gts)]),
    }
