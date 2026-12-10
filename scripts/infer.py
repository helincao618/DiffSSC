"""Complete the test scans with a trained diffusion model (optionally refined)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from diffssc.common import TEST_SEQS
from diffssc.dataset import N_GT, load_part, sample_paths
from diffssc.diffusion import DiffSSC, DiffusionConfig, batch_stat_norm
from diffssc.refine import load_refiner, refine_points

RADIUS_M = 60.0


def main() -> None:
    """Run inference and store predicted semantic points per frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--refine_ckpt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=6.0)
    parser.add_argument("--n_points", type=int, default=N_GT)
    parser.add_argument("--stride", type=int, default=1, help="evaluate every n-th test sample")
    parser.add_argument("--bn", default="batch", choices=["batch", "running"], help="BatchNorm statistics")
    parser.add_argument("--sampler", default="dpm", choices=["dpm", "ve"])
    parser.add_argument("--eta", type=float, default=1.0, help="stochasticity of the ve sampler")
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first n selected samples")
    parser.add_argument("--point_eps_scale", type=float, default=1.0, help="factor on the predicted point noise")
    parser.add_argument("--n_samples", type=int, default=1, help="union of this many independent samples")
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = DiffusionConfig(**ckpt["cfg"])
    cfg.sample_steps, cfg.guidance = args.steps, args.guidance
    model = DiffSSC(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    refiner = load_refiner(args.refine_ckpt, device) if args.refine_ckpt else None

    paths = sample_paths(TEST_SEQS)[:: args.stride]
    for path in tqdm(paths[: args.limit] if args.limit else paths):
        out_path = args.out / path.parent.name / path.name
        if out_path.exists():
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        part = torch.from_numpy(load_part(path)).to(device)
        gen = torch.Generator(device=device).manual_seed(int(path.stem))
        samples = []
        for _ in range(args.n_samples):
            norm_ctx = batch_stat_norm(model) if args.bn == "batch" else nullcontext()
            with torch.autocast("cuda", dtype=torch.float16), norm_ctx:
                sample = model.sample(
                    part,
                    args.n_points,
                    generator=gen,
                    sampler=args.sampler,
                    eta=args.eta,
                    point_eps_scale=args.point_eps_scale,
                )
            sample = sample.float()
            samples.append(sample[sample[:, :3].norm(dim=1) < RADIUS_M])
        pred = torch.cat(samples)
        xyz, label = pred[:, :3], pred[:, 3:].argmax(1)
        result = {
            "diff_xyz": xyz.cpu().numpy(),
            "diff_label": label.to(torch.uint8).cpu().numpy(),
            "sample_sizes": np.array([len(s) for s in samples]),
        }
        if refiner is not None:
            # Refine each sample on its own: the refiner degrades on denser-than-trained input.
            refined = [refine_points(refiner, s[:, :3], s[:, 3:].argmax(1)) for s in samples]
            r_xyz, r_label = (torch.cat(parts) for parts in zip(*refined))
            result |= {"refine_xyz": r_xyz.cpu().numpy(), "refine_label": r_label.to(torch.uint8).cpu().numpy()}
        np.savez(out_path, **result)


if __name__ == "__main__":
    main()
