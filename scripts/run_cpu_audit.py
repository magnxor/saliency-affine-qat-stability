#!/usr/bin/env python3
"""Deterministic CPU numerical audit for saliency-weighted affine QAT.

Generates results/cpu_audit_results.json with:
  1. Catastrophic cancellation sweep across bit widths (INT2/INT3/INT4) and outlier saliencies.
  2. Rounding-mode divergence (RHU vs RNE) across 4096 BF16/FP32 weight groups.
  3. Autograd gradient conditioning comparison (one-pass vs centered).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.affine_quant import (
    DEFAULT_CLIP_GRID,
    EPS,
    clip_sweep,
    fit_affine_centered,
    fit_affine_onepass,
    round_codes,
    wmean,
)


def run_cancellation_sweep() -> list[dict]:
    rows = []
    n_groups = 1024
    for bits in (2, 3, 4):
        qmax = 2**bits - 1
        for log_sal in (-3, -4, -5, -6, -7, -8):
            g = torch.Generator().manual_seed(1000 * bits - log_sal)
            x = torch.randn(n_groups, 128, generator=g) * 0.02
            x[:, 0] = -3.0
            h = torch.exp(torch.randn(n_groups, 128, generator=g) * 2.5)
            h[:, 0] = 10.0**log_sal
            h = h / h.mean(dim=-1, keepdim=True)

            lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
            q = round_codes((x - lo) / (hi - lo + EPS) * qmax, qmax, mode="rne")
            mq = wmean(q, h)
            vq_old = wmean(q * q, h) - mq * mq

            _, r_fp64 = clip_sweep(x, h, qmax=qmax, centered=True, round_mode="rne", fp64=True)
            _, r_old = clip_sweep(x, h, qmax=qmax, centered=False, round_mode="rne")
            _, r_new = clip_sweep(x, h, qmax=qmax, centered=True, round_mode="rne")

            wmse_fp64 = float(wmean((r_fp64.double() - x.double()).square(), h.double()).mean())
            wmse_old = float(wmean((r_old.double() - x.double()).square(), h.double()).mean())
            wmse_new = float(wmean((r_new.double() - x.double()).square(), h.double()).mean())

            rows.append({
                "bits": bits,
                "qmax": qmax,
                "outlier_saliency_log10": log_sal,
                "n_groups": n_groups,
                "var_q_le_0_pct": round(float((vq_old <= 0).float().mean()) * 100.0, 2),
                "denom_le_0_pct": round(float((vq_old + EPS <= 0).float().mean()) * 100.0, 2),
                "exploded_gt10_pct": round(float((r_old.abs().amax(dim=-1) > 10.0).float().mean()) * 100.0, 2),
                "max_abs_r_onepass": round(float(r_old.abs().max()), 3),
                "max_abs_r_centered": round(float(r_new.abs().max()), 3),
                "max_err_vs_fp64_onepass": round(float((r_old - r_fp64).abs().max()), 4),
                "max_err_vs_fp64_centered": round(float((r_new - r_fp64).abs().max()), 6),
                "wmse_ratio_onepass_vs_fp64": round(wmse_old / max(wmse_fp64, 1e-30), 4),
                "wmse_ratio_centered_vs_fp64": round(wmse_new / max(wmse_fp64, 1e-30), 6),
            })
    return rows


def run_rounding_audit() -> list[dict]:
    rows = []
    n_groups = 4096
    for bits in (2, 3, 4):
        qmax = 2**bits - 1
        for dtype_name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            g = torch.Generator().manual_seed(500 + bits)
            w = (torch.randn(n_groups, 128, generator=g) * 0.05).to(dtype)
            h = torch.exp(torch.randn(n_groups, 128, generator=g) * 2.5)
            h = h / h.mean(dim=-1, keepdim=True)

            xf = w.float()
            lo, hi = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
            center, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            any_code_diff = torch.zeros(n_groups, dtype=torch.bool)
            for f in DEFAULT_CLIP_GRID:
                c_lo, c_hi = center - half * f, center + half * f
                u = (xf - c_lo) / (c_hi - c_lo + EPS) * qmax
                q_rne = round_codes(u, qmax, mode="rne")
                q_rhu = round_codes(u, qmax, mode="rhu")
                any_code_diff |= (q_rne != q_rhu).any(dim=-1)

            f_rne, _ = clip_sweep(w, h, qmax=qmax, centered=True, round_mode="rne")
            f_rhu, _ = clip_sweep(w, h, qmax=qmax, centered=True, round_mode="rhu")
            rows.append({
                "bits": bits,
                "dtype": dtype_name,
                "n_groups": n_groups,
                "code_diff_groups": int(any_code_diff.sum()),
                "code_diff_pct": round(float(any_code_diff.float().mean()) * 100.0, 2),
                "best_f_diff_groups": int((f_rne != f_rhu).sum()),
                "best_f_diff_pct": round(float((f_rne != f_rhu).float().mean()) * 100.0, 3),
            })
    return rows


def run_autograd_audit() -> dict:
    g = torch.Generator().manual_seed(355)
    x0 = torch.randn(64, 128, generator=g) * 0.02
    x0[:, 0] = -3.0
    h = torch.exp(torch.randn(64, 128, generator=g) * 2.5)
    h[:, 0] = 1e-5
    h = h / h.mean(dim=-1, keepdim=True)
    lo, hi = x0.amin(dim=-1, keepdim=True), x0.amax(dim=-1, keepdim=True)
    q = round_codes((x0 - lo) / (hi - lo + EPS) * 15.0, 15, mode="rne")

    x_old = x0.clone().requires_grad_(True)
    fit_affine_onepass(q, x_old, h).pow(2).mean().backward()
    x_new = x0.clone().requires_grad_(True)
    fit_affine_centered(q, x_new, h).pow(2).mean().backward()

    return {
        "n_groups": 64,
        "max_abs_grad_onepass": round(float(x_old.grad.abs().max()), 4),
        "max_abs_grad_centered": round(float(x_new.grad.abs().max()), 6),
        "grad_amplification_ratio": round(float(x_old.grad.abs().max()) / max(float(x_new.grad.abs().max()), 1e-30), 1),
    }


def main() -> None:
    out = {
        "torch_version": torch.__version__,
        "cancellation_sweep": run_cancellation_sweep(),
        "rounding_audit": run_rounding_audit(),
        "autograd_audit": run_autograd_audit(),
    }
    out_path = ROOT / "results" / "cpu_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    print("Autograd audit:", out["autograd_audit"])
    for r in out["cancellation_sweep"]:
        if r["bits"] == 4:
            print(f"  INT4 h=1e{r['outlier_saliency_log10']}: var<=0={r['var_q_le_0_pct']:5.1f}%, max|r| old={r['max_abs_r_onepass']:9.2f} vs new={r['max_abs_r_centered']:.3f}, WMSE_ratio={r['wmse_ratio_onepass_vs_fp64']:.2f}x")


if __name__ == "__main__":
    main()
