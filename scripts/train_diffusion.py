"""Train the DiffSSC diffusion model (resumable)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from contextlib import nullcontext
from pathlib import Path

import spconv.pytorch as spconv
import torch
from torch.utils.data import DataLoader, Subset

from diffssc.common import TRAIN_SEQS, VAL_SEQS
from diffssc.dataset import N_GT, DiffusionDataset, collate
from diffssc.diffusion import DiffSSC, DiffusionConfig, batch_stat_norm


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _conv_weights(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Weights of all sparse convolutions; each is bias-free and followed by BatchNorm."""
    convs = [m for m in model.modules() if isinstance(m, spconv.conv.SparseConvolution)]
    assert all(m.bias is None for m in convs)
    return [m.weight for m in convs]


@torch.no_grad()
def _project_norms(weights: list[torch.nn.Parameter], norms: list[torch.Tensor]) -> None:
    """Rescale weights to fixed norms.

    A bias-free convolution followed by BatchNorm is invariant to its weight scale, so
    this leaves the function unchanged but stops the unbounded weight growth that
    eventually overflows the fp16 activations spconv uses under autocast.
    """
    for w, norm in zip(weights, norms):
        w.mul_(norm / w.norm().clamp_min(1e-12))


@torch.no_grad()
def validate(model: DiffSSC, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Average losses on a fixed validation subset, with running and with batch BN statistics."""
    model.eval()
    out = {}
    for name in ("running", "batch"):
        torch.manual_seed(0)
        logs = []
        for batch in loader:
            b = _to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16), (
                batch_stat_norm(model) if name == "batch" else nullcontext()
            ):
                _, log = model.training_loss(b["gt"], b["gt_batch"], b["part"], b["part_batch"])
            logs.append(log)
        out |= {f"{name}_{k}": sum(log[k] for log in logs) / len(logs) for k in ("loss", "l2")}
    model.train()
    return out


def main() -> None:
    """Train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--schedule", default="cosine", choices=["linear", "cosine", "sigmoid"])
    parser.add_argument("--no_global_reg", action="store_true", help="disable the global moment regularization")
    parser.add_argument("--max_samples", type=int, default=0, help="debug: limit the training set")
    parser.add_argument("--n_gt", type=int, default=N_GT, help="target points per sample")
    parser.add_argument("--gt_cache", default="samples", help="cache subdirectory holding the targets")
    parser.add_argument("--init", type=Path, help="start from these model weights (fresh optimizer)")
    args = parser.parse_args()

    cfg = DiffusionConfig(schedule=args.schedule)
    if args.no_global_reg:
        cfg.lambda_p = cfg.lambda_s = 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({"args": vars(args) | {"out": str(args.out)}, "cfg": dataclasses.asdict(cfg)}, indent=1))

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = DiffSSC(cfg).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    conv_weights = _conv_weights(model)
    conv_norms = [w.detach().norm() for w in conv_weights]
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=5, gamma=0.5)
    scaler = torch.amp.GradScaler(growth_interval=500)

    start_epoch = 0
    last = args.out / "last.pt"
    if last.exists():
        ckpt = torch.load(last, map_location=device)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        sched.load_state_dict(ckpt["sched"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {ckpt['epoch']}")
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d) and not torch.isfinite(m.running_var).all():
                m.reset_running_stats()
    _project_norms(conv_weights, conv_norms)

    data_kw = {"n_gt": args.n_gt, "gt_cache": args.gt_cache}
    train_set = DiffusionDataset(TRAIN_SEQS, augment=True, **data_kw)
    if args.max_samples:
        train_set = Subset(train_set, range(args.max_samples))
    val_set = DiffusionDataset(VAL_SEQS, augment=False, **data_kw)
    val_set = Subset(val_set, range(0, len(val_set), max(1, len(val_set) // 100)))
    loader_kw = {"collate_fn": collate, "num_workers": args.workers, "pin_memory": True, "persistent_workers": True}
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, **loader_kw)

    log_path = args.out / "log.jsonl"
    step = start_epoch * len(train_loader)
    skipped = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            b = _to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss, log = model.training_loss(b["gt"], b["gt_batch"], b["part"], b["part_batch"])
            step += 1
            # A non-finite forward pass is not a loss-scale problem; letting GradScaler
            # see it would only shrink the scale.
            if not torch.isfinite(loss):
                skipped += 1
                del loss, log
                continue
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optim)
            scaler.update()
            _project_norms(conv_weights, conv_norms)
            if step % 100 == 0:
                rate = (i + 1) / (time.time() - t0)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": step, "epoch": epoch, "lr": optim.param_groups[0]["lr"], "it_s": rate, "amp_scale": scaler.get_scale(), "skipped": skipped, **log}) + "\n")
        sched.step()
        val = validate(model, val_loader, device)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": step, "epoch": epoch, "val": val}) + "\n")
        state = {
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch,
            "cfg": dataclasses.asdict(cfg),
        }
        torch.save(state, args.out / f"epoch{epoch:02d}.pt")
        torch.save(state, last)
        print(f"epoch {epoch} done in {(time.time() - t0) / 3600:.2f} h, val {val}")


if __name__ == "__main__":
    main()
