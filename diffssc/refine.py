"""Refinement / upsampling: k offsets per point, semantics copied to the new points."""

from __future__ import annotations

from pathlib import Path

import torch
from torch_cluster import knn

from diffssc.common import NUM_CLASSES
from diffssc.diffusion import XYZ_FEATURE_SCALE
from diffssc.networks import Refiner, voxelize

UP_FACTOR = 6
RESOLUTION = 0.05


def refiner_input(xyz: torch.Tensor, label: torch.Tensor, batch: torch.Tensor, batch_size: int):
    """Voxelize semantic points with xyz + one-hot features."""
    feats = torch.cat([xyz / XYZ_FEATURE_SCALE, torch.nn.functional.one_hot(label.long(), NUM_CLASSES).to(xyz.dtype)], 1)
    return voxelize(xyz, batch, feats, RESOLUTION, batch_size)


def chamfer(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Symmetric mean nearest-neighbour distance between two point sets."""
    p_to_g = knn(gt, pred, 1)[1]
    g_to_p = knn(pred, gt, 1)[1]
    return (pred - gt[p_to_g]).norm(dim=1).mean() + (gt - pred[g_to_p]).norm(dim=1).mean()


def load_refiner(path: Path, device: torch.device) -> Refiner:
    """Load a trained refiner in eval mode."""
    model = Refiner(3 + NUM_CLASSES, UP_FACTOR).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device)["model"])
    return model


@torch.no_grad()
def refine_points(model: Refiner, xyz: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Upsample one completed scan by ``UP_FACTOR``; every new point keeps its source label."""
    batch = torch.zeros(len(xyz), dtype=torch.long, device=xyz.device)
    offsets = model(refiner_input(xyz, label, batch, 1)).float()
    return (xyz[:, None] + offsets).reshape(-1, 3), label.repeat_interleave(UP_FACTOR)
