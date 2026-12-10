"""Train the refinement network on jittered ground truth.

Input: N ground-truth points jittered by N(0, 0.2) clipped at 0.3 m. Target: a denser
ground-truth set. The Chamfer loss is computed inside a random 30 m box per sample to
keep the nearest-neighbour search cheap; the network itself always sees the full scene.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from diffssc.common import NUM_CLASSES, TRAIN_SEQS
from diffssc.dataset import N_GT, _augment_matrix, sample_paths
from diffssc.networks import Refiner
from diffssc.refine import UP_FACTOR, chamfer, refiner_input

CROP_M = 30.0


class RefineDataset(Dataset):
    """Jittered sparse ground truth paired with dense ground truth."""

    def __init__(self, seqs: list[str]) -> None:
        self.paths = sample_paths(seqs)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        rng = np.random.default_rng()
        data = np.load(self.paths[index])
        xyz, label = data["gt_xyz"], data["gt_label"]
        xyz = xyz @ _augment_matrix(rng).T
        sel = rng.choice(len(xyz), N_GT, replace=len(xyz) < N_GT)
        noisy = xyz[sel] + np.clip(rng.normal(0, 0.2, (N_GT, 3)), -0.3, 0.3)
        return (
            torch.from_numpy(noisy.astype(np.float32)),
            torch.from_numpy(label[sel].astype(np.int64)),
            torch.from_numpy(xyz.astype(np.float32)),
        )


def _crop(points: torch.Tensor, center: torch.Tensor, margin: float) -> torch.Tensor:
    return ((points[:, :2] - center[:2]).abs() < CROP_M / 2 + margin).all(1)


def main() -> None:
    """Train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=40_000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    model = Refiner(3 + NUM_CLASSES, UP_FACTOR).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(RefineDataset(TRAIN_SEQS), args.batch_size, shuffle=True, num_workers=8, collate_fn=list)
    step, t0 = 0, time.time()
    while step < args.iters:
        for samples in loader:
            noisy = torch.cat([s[0] for s in samples]).to(device)
            label = torch.cat([s[1] for s in samples]).to(device)
            batch = torch.arange(len(samples), device=device).repeat_interleave(N_GT)
            with torch.autocast("cuda", dtype=torch.float16):
                offsets = model(refiner_input(noisy, label, batch, len(samples))).float()
            dense = (noisy[:, None] + offsets).reshape(len(samples), -1, 3)
            loss = 0.0
            for i, (_, _, gt) in enumerate(samples):
                gt = gt.to(device)
                center = gt[torch.randint(len(gt), (1,), device=device)][0]
                pred = dense[i]
                loss = loss + chamfer(pred[_crop(pred, center, 0.0)], gt[_crop(gt, center, 0.0)])
            loss = loss / len(samples)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optim)
            scaler.update()
            step += 1
            if step % 100 == 0:
                with (args.out / "log.jsonl").open("a") as f:
                    f.write(json.dumps({"step": step, "cd": loss.item(), "it_s": step / (time.time() - t0)}) + "\n")
            if step % 5000 == 0 or step == args.iters:
                torch.save({"model": model.state_dict(), "step": step}, args.out / "last.pt")
            if step >= args.iters:
                break


if __name__ == "__main__":
    main()
