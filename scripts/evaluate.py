"""Voxelize predicted semantic points and score them against SSC ground truth.

Reported splits:
``front_official``: front half vs. the official SemanticKITTI v1.1 labels/invalid masks.
``front``/``rear``: both halves vs. the generated ground truth (``gen_ssc_gt.py``).
``panoramic``: front + rear confusion matrices summed (generated ground truth).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from diffssc.common import CACHE_ROOT, GRID_SHAPE, TEST_SEQS, read_ssc_gt
from diffssc.metrics import SSCMetric
from diffssc.voxelize import HALVES, vote_grid


def load_generated_gt(seq: str, frame: int) -> dict[str, np.ndarray]:
    """Load the generated front/rear labels and invalid masks."""
    data = np.load(CACHE_ROOT / "ssc_gt" / seq / f"{frame:06d}.npz")
    out = {}
    for h in HALVES:
        out[f"label_{h}"] = data[f"label_{h}"]
        out[f"invalid_{h}"] = np.unpackbits(data[f"invalid_{h}"]).reshape(GRID_SHAPE)
    return out


def main() -> None:
    """Evaluate a prediction directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pred", type=Path, required=True, help="directory with <seq>/<frame>.npz (the samples cache for --key input)"
    )
    parser.add_argument("--key", default="diff", choices=["diff", "refine", "input", "target"])
    parser.add_argument("--out_dir", type=Path, help="where to write the metrics json (default: --pred)")
    parser.add_argument("--min_count", type=int, default=1, help="minimum points per occupied voxel")
    args = parser.parse_args()

    metrics = {name: SSCMetric() for name in ("front_official", "front", "rear")}
    files = [
        p
        for seq in TEST_SEQS
        for p in sorted((args.pred / seq).glob("*.npz"))
        if (CACHE_ROOT / "ssc_gt" / seq / p.name).exists()
    ]
    for path in tqdm(files):
        seq, frame = path.parent.name, int(path.stem)
        data = np.load(path)
        if args.key == "input":
            xyz, label = data["part_xyz"], data["part_prob"].astype(np.float32).argmax(1)
        elif args.key == "target":
            xyz, label = data["gt_xyz"], data["gt_label"]
        else:
            xyz, label = data[f"{args.key}_xyz"], data[f"{args.key}_label"]
        label = label.astype(np.int64) + 1
        gt = load_generated_gt(seq, frame)
        for h in HALVES:
            pred = vote_grid(xyz, label, h, args.min_count)
            metrics[h].add(pred, gt[f"label_{h}"], gt[f"invalid_{h}"])
            if h == "front":
                off_label, off_invalid = read_ssc_gt(seq, frame)
                metrics["front_official"].add(pred, off_label, off_invalid)

    report = {name: m.summary() for name, m in metrics.items()}
    report["panoramic"] = metrics["front"].merge(metrics["rear"]).summary()
    report["n_frames"] = len(files)
    suffix = f"_min{args.min_count}" if args.min_count > 1 else ""
    out = (args.out_dir or args.pred) / f"metrics_{args.key}{suffix}.json"
    out.write_text(json.dumps(report, indent=1))
    for name in ("front_official", "front", "rear", "panoramic"):
        print(f"{name:15s} IoU {report[name]['IoU']:.2f}  mIoU {report[name]['mIoU']:.2f}")


if __name__ == "__main__":
    main()
