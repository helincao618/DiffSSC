"""Render bird's-eye and oblique views of input, completion, refinement and SSC ground truth."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from diffssc.common import CACHE_ROOT, CLASS_NAMES, FRONT_MIN, GRID_SHAPE, VOXEL_SIZE, read_ssc_gt  # noqa: E402
from diffssc.dataset import N_GT, load_part, sample_paths  # noqa: E402
from diffssc.diffusion import DiffSSC, DiffusionConfig, batch_stat_norm  # noqa: E402
from diffssc.refine import load_refiner, refine_points  # noqa: E402

# SemanticKITTI learning-label colours (RGB), classes 0..18.
COLORS = (
    np.array(
        [
            [100, 150, 245], [100, 230, 245], [30, 60, 150], [80, 30, 180], [100, 80, 250],
            [255, 30, 30], [255, 40, 200], [150, 30, 90], [255, 0, 255], [255, 150, 255],
            [75, 0, 75], [175, 0, 75], [255, 200, 0], [255, 120, 50], [0, 175, 0],
            [135, 60, 0], [150, 240, 80], [255, 240, 150], [255, 0, 0],
        ]
    )
    / 255.0
)
VIEW_M = 51.2


def _voxel_points(label: np.ndarray, half: str) -> tuple[np.ndarray, np.ndarray]:
    """Occupied voxel centres (velodyne frame) and labels 0..18 of one SSC half."""
    idx = np.argwhere((label > 0) & (label < 255))
    xyz = FRONT_MIN + (idx + 0.5) * VOXEL_SIZE
    if half == "rear":
        xyz[:, :2] *= -1
    return xyz, label[tuple(idx.T)].astype(np.int64) - 1


def _bev(ax, xyz: np.ndarray, label: np.ndarray, title: str, size: float) -> None:
    half_width = -FRONT_MIN[1]
    keep = (np.abs(xyz[:, 0]) < VIEW_M) & (np.abs(xyz[:, 1]) < half_width)
    xyz, label = xyz[keep], label[keep]
    order = np.argsort(xyz[:, 2])
    ax.scatter(xyz[order, 0], xyz[order, 1], c=COLORS[label[order]], s=size, linewidths=0)
    ax.plot([0], [0], marker="^", color="white", markersize=6)
    ax.set_xlim(-VIEW_M, VIEW_M)
    ax.set_ylim(-half_width, half_width)
    ax.set_aspect("equal")
    ax.set_facecolor("black")
    ax.set_title(f"{title}\n{len(xyz):,} pts", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def _oblique(ax, xyz: np.ndarray, label: np.ndarray, title: str, max_points: int = 120_000) -> None:
    keep = (xyz[:, 0] > -5) & (xyz[:, 0] < 40) & (np.abs(xyz[:, 1]) < 20) & (xyz[:, 2] < 5)
    xyz, label = xyz[keep], label[keep]
    if len(xyz) > max_points:
        sel = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, label = xyz[sel], label[sel]
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=COLORS[label], s=0.3, linewidths=0)
    ax.view_init(elev=28, azim=200)
    ax.set_xlim(-5, 40)
    ax.set_ylim(-20, 20)
    ax.set_zlim(-3, 6)
    ax.set_box_aspect((45, 40, 9))
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def main() -> None:
    """Sample one test frame and write the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--refine_ckpt", type=Path, required=True)
    parser.add_argument("--index", type=int, default=100, help="index into the seq 08 samples")
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--point_eps_scale", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    model = DiffSSC(DiffusionConfig(**state["cfg"])).cuda().eval()
    model.load_state_dict(state["model"])
    model.cfg.guidance = 1.0
    refiner = load_refiner(args.refine_ckpt, torch.device("cuda"))

    path = sample_paths(["08"])[args.index]
    frame = int(path.stem)
    data = np.load(path)
    part = torch.from_numpy(load_part(path)).cuda()
    samples = []
    for k in range(args.n_samples):
        gen = torch.Generator(device="cuda").manual_seed(k)
        with torch.autocast("cuda", dtype=torch.float16), batch_stat_norm(model):
            pred = model.sample(
                part, N_GT, generator=gen, sampler="ve", eta=0.0, point_eps_scale=args.point_eps_scale
            ).float()
        samples.append((pred[:, :3], pred[:, 3:].argmax(1)))
    refined = [refine_points(refiner, xyz, lab) for xyz, lab in samples]

    def to_np(pts):
        return torch.cat([p[0] for p in pts]).cpu().numpy(), torch.cat([p[1] for p in pts]).cpu().numpy()

    official, _ = read_ssc_gt("08", frame)
    gen_gt = np.load(CACHE_ROOT / "ssc_gt" / "08" / f"{frame:06d}.npz")
    gt_front = _voxel_points(official, "front")
    gt_rear = _voxel_points(gen_gt["label_rear"].reshape(GRID_SHAPE), "rear")
    gt = (np.concatenate([gt_front[0], gt_rear[0]]), np.concatenate([gt_front[1], gt_rear[1]]))
    panels = [
        ("Input scan + Cylinder3D", (data["part_xyz"], data["part_prob"].astype(np.float32).argmax(1)), 1.5),
        ("Diffusion (1 sample)", to_np(samples[:1]), 0.3),
        ("Diffusion + refinement", to_np(refined[:1]), 0.1),
        (f"Union of {args.n_samples} + refinement", to_np(refined), 0.05),
        ("GT voxels (front official, rear generated)", gt, 0.4),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(20, 16), facecolor="white")
    for ax, (title, (xyz, lab), size) in zip(axes.flat, panels):
        _bev(ax, xyz, lab, title, size * 3)
    axes.flat[-1].axis("off")
    handles = [Patch(color=COLORS[i], label=name) for i, name in enumerate(CLASS_NAMES)]
    axes.flat[-1].legend(handles=handles, loc="center", ncol=2, fontsize=12, frameon=False)
    fig.suptitle(
        f"SemanticKITTI seq 08 frame {frame:06d} - bird's-eye view of the panoramic SSC volume "
        "(102.4 m x 51.2 m, sensor at the triangle, driving direction +x)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    bev_path = args.out / f"bev_{frame:06d}.png"
    fig.savefig(bev_path, dpi=110)
    plt.close(fig)

    fig = plt.figure(figsize=(20, 6), facecolor="white")
    for i, (title, (xyz, lab), _) in enumerate([panels[0], panels[2], panels[4]]):
        _oblique(fig.add_subplot(1, 3, i + 1, projection="3d"), xyz, lab, title)
    fig.suptitle(f"seq 08 frame {frame:06d} - oblique view of the area ahead", fontsize=12)
    fig.tight_layout()
    obl_path = args.out / f"oblique_{frame:06d}.png"
    fig.savefig(obl_path, dpi=110)
    plt.close(fig)
    print(bev_path, obl_path)


if __name__ == "__main__":
    main()
