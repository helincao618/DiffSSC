"""DiffSSC diffusion: noise schedules, anisotropic local noise, losses and sampling.

Points and semantic logits are diffused jointly as local offsets,
``y_t = y_0 + sqrt(1 - abar_t) * W * eps`` with ``W = diag(sigma_p I_3, sigma_s I_C)``,
and the network predicts the unit-variance ``eps``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler
from torch import nn

from diffssc.common import NUM_CLASSES
from diffssc.networks import Denoiser, SparseEncoder, voxelize

FEAT_DIM = 3 + NUM_CLASSES
# Scale that maps one-hot / probability vectors into the logit domain that gets noised.
LOGIT_SCALE = 1.0
XYZ_FEATURE_SCALE = 30.0


def make_betas(kind: str, t_steps: int, beta_start: float, beta_end: float) -> np.ndarray:
    """Return the per-step noise intensities beta_1..beta_T.

    ``cosine`` uses an increasing ``1 - cos`` ramp from ``beta_start`` to ``beta_end``.
    """
    x = np.arange(t_steps, dtype=np.float64) / t_steps
    if kind == "linear":
        ramp = x
    elif kind == "cosine":
        ramp = 0.5 * (1.0 - np.cos(x * np.pi))
    elif kind == "sigmoid":
        ramp = 1.0 / (1.0 + np.exp(-(12.0 * x - 6.0)))
    else:
        raise ValueError(f"unknown schedule {kind}")
    return beta_start + ramp * (beta_end - beta_start)


@dataclass
class DiffusionConfig:
    """Hyper-parameters of the diffusion process (defaults from the paper)."""

    schedule: str = "cosine"
    t_steps: int = 1000
    beta_start: float = 3.5e-5
    beta_end: float = 0.007
    sigma_p: float = 1.0
    sigma_s: float = 0.2
    lambda_p: float = 5.0
    lambda_s: float = 4.0
    resolution: float = 0.05
    uncond_prob: float = 0.1
    guidance: float = 6.0
    sample_steps: int = 50


@contextmanager
def batch_stat_norm(model: nn.Module) -> Iterator[None]:
    """Normalize with the statistics of the current batch, leaving running stats untouched.

    BatchNorm running statistics average over all noise levels and fit no single
    step well, so inference can use per-batch statistics as during training.
    """
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    saved = [(m.training, m.momentum) for m in norms]
    for m in norms:
        m.train()
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, (training, momentum) in zip(norms, saved):
            m.train(training)
            m.momentum = momentum


def _input_features(y: torch.Tensor) -> torch.Tensor:
    """Network input features: xyz rescaled to ~unit range plus semantic logits.

    Raw metre coordinates make the first convolution's weight gradient (a sum over all
    voxels) overflow in fp16, which spconv uses under autocast.
    """
    return torch.cat([y[:, :3] / XYZ_FEATURE_SCALE, y[:, 3:]], 1)


def _drop_condition(cond, drop: torch.Tensor):
    """Zero the encoded condition features of the samples flagged in ``drop`` (B,).

    Dropping the encoder output instead of zeroing the input scan avoids collapsing the
    scan into a single voxel, whose zero-variance BatchNorm batches explode gradients.
    """
    keep = (~drop)[cond.indices[:, 0].long()].to(cond.features.dtype)
    return cond.replace_feature(cond.features * keep[:, None])


def _skewness(x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean()
    return (centered**3).mean() / (centered.pow(2).mean().sqrt() ** 3 + 1e-8)


class DiffSSC(nn.Module):
    """Condition encoder plus MinkUNet denoiser."""

    def __init__(self, cfg: DiffusionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.cond_encoder = SparseEncoder(FEAT_DIM)
        self.denoiser = Denoiser(FEAT_DIM, FEAT_DIM)
        betas = make_betas(cfg.schedule, cfg.t_steps, cfg.beta_start, cfg.beta_end)
        self.register_buffer("betas", torch.tensor(betas, dtype=torch.float32), persistent=False)
        abar = torch.tensor(np.cumprod(1.0 - betas), dtype=torch.float32)
        self.register_buffer("sqrt_one_minus_abar", (1.0 - abar).sqrt(), persistent=False)
        w = torch.cat([torch.full((3,), cfg.sigma_p), torch.full((NUM_CLASSES,), cfg.sigma_s)])
        self.register_buffer("noise_scale", w, persistent=False)

    def encode_condition(self, xyz: torch.Tensor, feats: torch.Tensor, batch: torch.Tensor, batch_size: int):
        """Encode the conditional semantic scan into stride-16 features."""
        field = voxelize(xyz, batch, _input_features(feats), self.cfg.resolution, batch_size)
        return self.cond_encoder(field.sparse)

    def predict_noise(self, y_t: torch.Tensor, batch: torch.Tensor, cond, t: torch.Tensor, batch_size: int):
        """Run the denoiser on noisy semantic points ``y_t`` of shape (N, 3 + C)."""
        field = voxelize(y_t[:, :3], batch, _input_features(y_t), self.cfg.resolution, batch_size)
        return self.denoiser(field, cond, t)

    def training_loss(self, gt: torch.Tensor, gt_batch: torch.Tensor, part: torch.Tensor, part_batch: torch.Tensor):
        """Compute the local L2 loss plus the global moment regularization.

        Parameters
        ----------
        gt : torch.Tensor
            (N, 3 + C) ground-truth points with semantic logits.
        gt_batch : torch.Tensor
            (N,) batch index of ``gt``.
        part : torch.Tensor
            (M, 3 + C) conditional scan: xyz and Cylinder3D probabilities (logit scaled).
        part_batch : torch.Tensor
            (M,) batch index of ``part``.

        Returns
        -------
        tuple[torch.Tensor, dict[str, float]]
            Total loss and the individual terms for logging.
        """
        cfg = self.cfg
        batch_size = int(gt_batch.max()) + 1
        t = torch.randint(0, cfg.t_steps, (batch_size,), device=gt.device)
        eps = torch.randn_like(gt)
        y_t = gt + self.sqrt_one_minus_abar[t][gt_batch, None] * self.noise_scale * eps

        cond = self.encode_condition(part[:, :3], part, part_batch, batch_size)
        if torch.rand(()) < cfg.uncond_prob:
            cond = _drop_condition(cond, torch.ones(batch_size, dtype=torch.bool, device=gt.device))
        pred = self.predict_noise(y_t, gt_batch, cond, t, batch_size).float()

        loss_l2 = ((pred - eps) ** 2).mean()
        ep, es = pred[:, :3], pred[:, 3:]
        terms = {
            "p_mean": ep.mean() ** 2,
            "p_var": (ep.std() - 1.0) ** 2,
            "s_mean": es.mean() ** 2,
            "s_var": (es.std() - 1.0) ** 2,
            "s_skew": _skewness(es) ** 2,
        }
        loss = (
            loss_l2
            + cfg.lambda_p * (terms["p_mean"] + terms["p_var"])
            + cfg.lambda_s * (terms["s_mean"] + terms["s_var"] + terms["s_skew"])
        )
        logs = {"loss": loss.item(), "l2": loss_l2.item(), **{k: v.item() for k, v in terms.items()}}
        return loss, logs

    def make_scheduler(self) -> DPMSolverMultistepScheduler:
        """DPM-Solver++ (SDE, 2nd order) over the trained beta schedule."""
        sched = DPMSolverMultistepScheduler(
            num_train_timesteps=self.cfg.t_steps,
            trained_betas=self.betas.cpu().numpy(),
            algorithm_type="sde-dpmsolver++",
            solver_order=2,
        )
        sched.set_timesteps(self.cfg.sample_steps)
        return sched

    @torch.no_grad()
    def sample(
        self,
        part: torch.Tensor,
        n_points: int,
        *,
        generator: torch.Generator | None = None,
        sampler: str = "dpm",
        eta: float = 1.0,
        init: torch.Tensor | None = None,
        start_index: int = 0,
        point_eps_scale: float = 1.0,
    ) -> torch.Tensor:
        """Complete one scan.

        The conditional scan is duplicated to ``n_points`` and noised, then the offset
        from that starting point is denoised in the noise-normalized space
        ``z = (y - y_init) / W``.

        Parameters
        ----------
        part : torch.Tensor
            (M, 3 + C) conditional scan of a single sample.
        n_points : int
            Number of generated points.
        generator : torch.Generator, optional
            Random generator for reproducible sampling.
        sampler : str
            ``dpm`` (DPM-Solver++) or ``ve`` (variance-exploding DDIM).
        eta : float
            Stochasticity of the ``ve`` sampler: 0 is deterministic, 1 is ancestral.
        init : torch.Tensor, optional
            (n_points, 3 + C) starting points instead of the duplicated scan (diagnostics).
        start_index : int
            Skip the first sampling steps of the ``ve`` sampler (diagnostics, with ``init``).
        point_eps_scale : float
            Factor on the predicted point noise. The global regularization forces a unit
            variance although only the surface-normal part is predictable, so unscaled
            steps overshoot the surface.

        Returns
        -------
        torch.Tensor
            (n_points, 3 + C) generated points with semantic logits.
        """
        device = part.device
        reps = int(np.ceil(n_points / len(part)))
        y_init = part.repeat(reps, 1)[:n_points] if init is None else init
        # Conditional and unconditional branches run as one batch of two.
        batch = torch.arange(2, device=device).repeat_interleave(n_points)
        part_batch = torch.arange(2, device=device).repeat_interleave(len(part))
        both = torch.cat([part, part])
        cond = self.encode_condition(both[:, :3], both, part_batch, 2)
        cond = _drop_condition(cond, torch.tensor([False, True], device=device))

        def guided_noise(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            y_t = y_init + z * self.noise_scale
            t_b = t.to(device).repeat(2)
            eps_c, eps_u = self.predict_noise(torch.cat([y_t, y_t]), batch, cond, t_b, 2).float().chunk(2)
            eps = eps_u + self.cfg.guidance * (eps_c - eps_u)
            eps[:, :3] *= point_eps_scale
            return eps

        sched = self.make_scheduler()
        z = torch.randn(y_init.shape, device=device, generator=generator)
        if sampler == "dpm":
            for t in sched.timesteps:
                z = sched.step(guided_noise(z, t), t, z, generator=generator).prev_sample
        else:
            # Ancestral / DDIM sampler for the variance-exploding form y_t = y_0 + sigma_t * eps.
            sigmas = self.sqrt_one_minus_abar[sched.timesteps.to(device)].tolist() + [0.0]
            z = z * sigmas[start_index] / sigmas[0]
            for i, t in list(enumerate(sched.timesteps))[start_index:]:
                s_t, s_next = sigmas[i], sigmas[i + 1]
                eps = guided_noise(z, t)
                z0 = z - s_t * eps
                c = eta * (s_next**2 * (s_t**2 - s_next**2) / s_t**2) ** 0.5
                z = z0 + (s_next**2 - c**2) ** 0.5 * eps
                if c > 0:
                    z = z + c * torch.randn(z.shape, device=device, generator=generator)
        return y_init + z * self.noise_scale
