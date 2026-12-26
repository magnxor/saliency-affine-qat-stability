"""Saliency-weighted affine least-squares dequantizer and clipping-range sweep.

Compares the numerically unstable one-pass variance/covariance estimator
(E[q^2] - E[q]^2) against the centered two-pass estimator (E[(q - E[q])^2]),
and compares round-half-up (floor(u + 0.5)) against round-to-nearest-even
(torch.round / IEEE-754 rint).
"""

from __future__ import annotations

import torch

EPS: float = 1e-8
DEFAULT_CLIP_GRID: tuple[float, ...] = (
    0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00,
)


def wmean(t: torch.Tensor, h: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Weighted mean along the last dimension with safe denominator clamp."""
    return (h * t).sum(dim=-1, keepdim=True) / h.sum(dim=-1, keepdim=True).clamp_min(eps)


def round_codes(u: torch.Tensor, qmax: int, mode: str = "rne") -> torch.Tensor:
    """Quantize continuous coordinates u to integer codes in [0, qmax].

    Args:
        u: Normalized coordinates before rounding.
        qmax: Maximum unsigned integer code (2^bits - 1).
        mode: "rne" for IEEE-754 round-to-nearest-even (torch.round),
            or "rhu" for round-half-up (torch.floor(u + 0.5)).
    """
    if mode == "rne":
        return torch.round(u).clamp(0, qmax)
    if mode == "rhu":
        return torch.floor(u + 0.5).clamp(0, qmax)
    raise ValueError(f"Unsupported rounding mode: {mode!r}")


def fit_affine_onepass(
    q: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor | None = None,
    eps: float = EPS,
) -> torch.Tensor:
    """One-pass weighted least-squares affine fit: (E[q*x] - E[q]E[x]) / (E[q^2] - E[q]^2 + eps).

    Vulnerable to IEEE-754 catastrophic cancellation when E[q]^2 >> Var(q):
    for 4-bit codes (qmax=15), E[q^2] ~= 225 has ULP(225) = 2^-16 ~= 1.526e-5,
    which exceeds eps = 1e-8 by >1500x and can yield var_q <= 0.
    """
    mean = (lambda t: t.mean(dim=-1, keepdim=True)) if h is None else (lambda t: wmean(t, h, eps))
    mean_q, mean_x = mean(q), mean(x)
    var_q = mean(q * q) - mean_q * mean_q
    cov_qx = mean(q * x) - mean_q * mean_x
    slope = cov_qx / (var_q + eps)
    return slope * (q - mean_q) + mean_x


def fit_affine_centered(
    q: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor | None = None,
    eps: float = EPS,
) -> torch.Tensor:
    """Centered two-pass weighted least-squares affine fit.

    Computes dq = q - E[q] and dx = x - E[x] first, then Var(q) = E[dq^2] >= 0
    and Cov(q, x) = E[dq * dx]. Because h >= 0 and dq^2 >= 0 elementwise,
    Var(q) is guaranteed non-negative in IEEE-754 arithmetic and never suffers
    from catastrophic cancellation.
    """
    mean = (lambda t: t.mean(dim=-1, keepdim=True)) if h is None else (lambda t: wmean(t, h, eps))
    mean_q, mean_x = mean(q), mean(x)
    dq = q - mean_q
    dx = x - mean_x
    var_q = mean(dq * dq)
    cov_qx = mean(dq * dx)
    slope = cov_qx / (var_q + eps)
    return slope * dq + mean_x


@torch.no_grad()
def clip_sweep(
    x: torch.Tensor,
    h: torch.Tensor,
    *,
    qmax: int = 15,
    grid: tuple[float, ...] = DEFAULT_CLIP_GRID,
    centered: bool = True,
    round_mode: str = "rne",
    fp64: bool = False,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group clipping-range search minimizing saliency-weighted MSE.

    Returns (best_factor, reconstructed_weight) where reconstructed_weight has x.dtype.
    """
    xf = x.double() if fp64 else x.float()
    hf = h.double() if fp64 else h.float()
    lo, hi = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    center, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    fit_fn = fit_affine_centered if centered else fit_affine_onepass

    best_f = None
    best_err = None
    for f in grid:
        c_lo, c_hi = center - half * f, center + half * f
        u = (xf - c_lo) / (c_hi - c_lo + eps) * qmax
        q = round_codes(u, qmax, mode=round_mode)
        r = fit_fn(q, xf, hf, eps=eps).to(x.dtype)
        rf = r.double() if fp64 else r.float()
        err = wmean((rf - xf).square(), hf, eps=eps)
        if best_f is None:
            best_f = torch.full_like(err, f)
            best_err = err
        else:
            better = err < best_err
            best_f = torch.where(better, f, best_f)
            best_err = torch.where(better, err, best_err)

    c_lo, c_hi = center - half * best_f, center + half * best_f
    u = (xf - c_lo) / (c_hi - c_lo + eps) * qmax
    q = round_codes(u, qmax, mode=round_mode)
    recon = fit_fn(q, xf, hf, eps=eps).to(x.dtype)
    return best_f.float(), recon
