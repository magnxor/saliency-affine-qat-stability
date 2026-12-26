"""Triton CUDA kernels for saliency-weighted affine clipping-range sweeps.

Provides both the one-pass / round-half-up baseline kernel and the
numerically stable centered two-pass / round-to-nearest-even kernel.
"""

from __future__ import annotations

import torch
from .affine_quant import EPS

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def _sweep_onepass_rhu_kernel(
        x_ptr, h_ptr, grid_ptr, out_ptr, qmax, eps,
        GROUP: tl.constexpr, N_GRID: tl.constexpr, ROUND_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < GROUP
        x = tl.load(x_ptr + pid * GROUP + offs, mask=mask, other=0.0)
        h = tl.load(h_ptr + pid * GROUP + offs, mask=mask, other=0.0)

        sum_h = tl.sum(h, axis=0)
        x_min = tl.min(tl.where(mask, x, float("inf")), axis=0)
        x_max = tl.max(tl.where(mask, x, float("-inf")), axis=0)
        center = 0.5 * (x_min + x_max)
        half = 0.5 * (x_max - x_min)
        mean_x = tl.sum(h * x, axis=0) / sum_h

        best_err = 1.0e38
        best = tl.load(grid_ptr)
        for i in range(N_GRID):
            f = tl.load(grid_ptr + i)
            lo = center - half * f
            hi = center + half * f
            q = tl.floor((x - lo) / (hi - lo + eps) * qmax + 0.5)
            q = tl.minimum(tl.maximum(q, 0.0), qmax)
            mean_q = tl.sum(h * q, axis=0) / sum_h
            var_q = tl.sum(h * q * q, axis=0) / sum_h - mean_q * mean_q
            cov = tl.sum(h * q * x, axis=0) / sum_h - mean_q * mean_x
            r = cov / (var_q + eps) * (q - mean_q) + mean_x
            if ROUND_BF16:
                r = r.to(tl.bfloat16).to(tl.float32)
            d = r - x
            err = tl.sum(h * d * d, axis=0) / sum_h
            better = err < best_err
            best = tl.where(better, f, best)
            best_err = tl.where(better, err, best_err)
        tl.store(out_ptr + pid, best)

    @triton.jit
    def _sweep_centered_rne_kernel(
        x_ptr, h_ptr, grid_ptr, out_ptr, qmax, eps,
        GROUP: tl.constexpr, N_GRID: tl.constexpr, ROUND_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < GROUP
        x = tl.load(x_ptr + pid * GROUP + offs, mask=mask, other=0.0)
        h = tl.load(h_ptr + pid * GROUP + offs, mask=mask, other=0.0)

        sum_h = tl.maximum(tl.sum(h, axis=0), eps)
        x_min = tl.min(tl.where(mask, x, float("inf")), axis=0)
        x_max = tl.max(tl.where(mask, x, float("-inf")), axis=0)
        center = 0.5 * (x_min + x_max)
        half = 0.5 * (x_max - x_min)
        mean_x = tl.sum(h * x, axis=0) / sum_h
        dx = x - mean_x

        best_err = 1.0e38
        best = tl.load(grid_ptr)
        for i in range(N_GRID):
            f = tl.load(grid_ptr + i)
            lo = center - half * f
            hi = center + half * f
            u = (x - lo) / (hi - lo + eps) * qmax
            q = tl.extra.cuda.libdevice.rint(u)
            q = tl.minimum(tl.maximum(q, 0.0), qmax)
            mean_q = tl.sum(h * q, axis=0) / sum_h
            dq = q - mean_q
            var_q = tl.sum(h * dq * dq, axis=0) / sum_h
            cov = tl.sum(h * dq * dx, axis=0) / sum_h
            r = cov / (var_q + eps) * dq + mean_x
            if ROUND_BF16:
                r = r.to(tl.bfloat16).to(tl.float32)
            d = r - x
            err = tl.sum(h * d * d, axis=0) / sum_h
            better = err < best_err
            best = tl.where(better, f, best)
            best_err = tl.where(better, err, best_err)
        tl.store(out_ptr + pid, best)


def triton_affine_sweep(
    x: torch.Tensor,
    h: torch.Tensor,
    grid: tuple[float, ...],
    qmax: int,
    round_bf16: bool,
    *,
    centered_rne: bool = True,
    eps: float = EPS,
) -> torch.Tensor:
    """Launch either the centered+RNE or one-pass+RHU Triton sweep kernel on CUDA."""
    if not (TRITON_AVAILABLE and x.is_cuda):
        raise RuntimeError("triton_affine_sweep requires CUDA and Triton")
    group = x.shape[-1]
    x2 = x.reshape(-1, group).contiguous().float()
    h2 = h.reshape(-1, group).contiguous().float()
    grid_t = torch.tensor(grid, device=x.device, dtype=torch.float32)
    out = torch.empty(x2.shape[0], device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(group)
    fn = _sweep_centered_rne_kernel if centered_rne else _sweep_onepass_rhu_kernel
    fn[(x2.shape[0],)](
        x2, h2, grid_t, out, float(qmax), float(eps),
        GROUP=group, N_GRID=len(grid), ROUND_BF16=round_bf16, BLOCK=block,
        num_warps=max(1, min(4, block // 128)),
    )
    return out.view(*x.shape[:-1], 1)
