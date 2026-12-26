#!/usr/bin/env python3
"""GPU (CUDA + Triton) numerical stability & rounding audit for saliency-weighted
affine least-squares quantization sweeps.

Compares:
  1. One-pass variance/covariance (E[q^2] - E[q]^2) + round-half-up (floor(u + 0.5))
  2. Centered two-pass variance/covariance (E[(q - E[q])^2]) + round-to-nearest-even (rint)
  3. Reference FP64 PyTorch implementation (ground truth)
"""

import json
import math
import time
import torch
import torch.nn as nn

print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required")

GPU_NAME = torch.cuda.get_device_name(0)
GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {GPU_NAME} ({GPU_MEM_GB:.2f} GiB)")

import triton
import triton.language as tl

print("Triton:", triton.__version__)

EPS = 1e-8
INT_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)

# Detect RNE helper in Triton
HAS_LIBDEVICE_RINT = hasattr(tl, "extra") and hasattr(tl.extra, "cuda") and hasattr(tl.extra.cuda, "libdevice") and hasattr(tl.extra.cuda.libdevice, "rint")
print("Triton libdevice.rint:", HAS_LIBDEVICE_RINT)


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
        # Round-to-nearest-even (matches torch.round)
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


def run_triton_sweep(kernel_fn, x, h, grid, qmax, round_bf16, eps=EPS):
    group = x.shape[-1]
    x2 = x.reshape(-1, group).contiguous().float()
    h2 = h.reshape(-1, group).contiguous().float()
    grid_t = torch.tensor(grid, device=x.device, dtype=torch.float32)
    out = torch.empty(x2.shape[0], device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(group)
    kernel_fn[(x2.shape[0],)](
        x2, h2, grid_t, out, float(qmax), float(eps),
        GROUP=group, N_GRID=len(grid), ROUND_BF16=round_bf16, BLOCK=block,
        num_warps=max(1, min(4, block // 128)),
    )
    return out.view(*x.shape[:-1], 1)


def wmean(t, h):
    return (h * t).sum(dim=-1, keepdim=True) / h.sum(dim=-1, keepdim=True).clamp_min(EPS)


def fit_affine_onepass(q, x, h):
    mq, mx = wmean(q, h), wmean(x, h)
    s = (wmean(q * x, h) - mq * mx) / (wmean(q * q, h) - mq * mq + EPS)
    return s * (q - mq) + mx


def fit_affine_centered(q, x, h):
    mq, mx = wmean(q, h), wmean(x, h)
    dq, dx = q - mq, x - mx
    s = wmean(dq * dx, h) / (wmean(dq * dq, h) + EPS)
    return s * dq + mx


def torch_sweep(x, h, grid, qmax, dtype, centered=True, fp64=False):
    xf = x.double() if fp64 else x.float()
    hf = h.double() if fp64 else h.float()
    lo, hi = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    center, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    fit_fn = fit_affine_centered if centered else fit_affine_onepass
    best = best_err = None
    for f in grid:
        c_lo, c_hi = center - half * f, center + half * f
        q = torch.round((xf - c_lo) / (c_hi - c_lo + EPS) * qmax).clamp(0, qmax)
        r = fit_fn(q, xf, hf).to(dtype)
        rf = r.double() if fp64 else r.float()
        err = wmean((rf - xf).square(), hf)
        if best is None:
            best = torch.full_like(err, f)
            best_err = err
        else:
            better = err < best_err
            best = torch.where(better, f, best)
            best_err = torch.where(better, err, best_err)
    return best.float()


def reconstruct(x, h, f_best, qmax, dtype, centered=True, fp64=False):
    xf = x.double() if fp64 else x.float()
    hf = h.double() if fp64 else h.float()
    fb = f_best.double() if fp64 else f_best.float()
    lo, hi = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    center, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    c_lo, c_hi = center - half * fb, center + half * fb
    q = torch.round((xf - c_lo) / (c_hi - c_lo + EPS) * qmax).clamp(0, qmax)
    fit_fn = fit_affine_centered if centered else fit_affine_onepass
    return fit_fn(q, xf, hf).to(dtype)


results = {
    "gpu_name": GPU_NAME,
    "gpu_mem_gb": round(GPU_MEM_GB, 2),
    "torch_version": torch.__version__,
    "triton_version": triton.__version__,
    "exp1_parity": [],
    "exp2_cancellation_sweep": [],
    "exp3_real_llm": {},
    "exp4_triton_latency": [],
}

# ============================================================
# EXP 1: Triton vs PyTorch Parity (RHU+onepass vs RNE+centered)
# ============================================================
print("\n=== EXP 1: TRITON VS PYTORCH PARITY ===")
for bits in (2, 3, 4):
    qmax = 2**bits - 1
    for dtype_name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        g = torch.Generator(device="cuda").manual_seed(100 + bits)
        w = (torch.randn(64, 128, 128, generator=g, device="cuda") * 0.02).to(dtype)  # 8192 groups
        h = torch.exp(torch.randn(w.shape, generator=g, device="cuda") * 3.0)
        h = h / h.mean(dim=-1, keepdim=True)

        f_ref_fp32 = torch_sweep(w, h, INT_GRID, qmax, dtype, centered=True, fp64=False)
        f_onepass_rhu = run_triton_sweep(_sweep_onepass_rhu_kernel, w, h, INT_GRID, qmax, dtype == torch.bfloat16)
        f_centered_rne = run_triton_sweep(_sweep_centered_rne_kernel, w, h, INT_GRID, qmax, dtype == torch.bfloat16)

        match_old = float((f_onepass_rhu == f_ref_fp32).float().mean())
        match_new = float((f_centered_rne == f_ref_fp32).float().mean())

        r_ref = reconstruct(w, h, f_ref_fp32, qmax, dtype, centered=True)
        r_old = reconstruct(w, h, f_onepass_rhu, qmax, dtype, centered=False)
        r_new = reconstruct(w, h, f_centered_rne, qmax, dtype, centered=True)

        exact_r_old = float((r_old == r_ref).all(dim=-1).float().mean())
        exact_r_new = float((r_new == r_ref).all(dim=-1).float().mean())
        row = {
            "bits": bits, "dtype": dtype_name, "n_groups": 8192,
            "f_match_onepass_rhu": round(match_old, 6),
            "f_match_centered_rne": round(match_new, 6),
            "exact_recon_match_onepass_rhu": round(exact_r_old, 6),
            "exact_recon_match_centered_rne": round(exact_r_new, 6),
        }
        results["exp1_parity"].append(row)
        print(f"  INT{bits} {dtype_name}: f_match old={match_old*100:.2f}% -> new={match_new*100:.2f}% | exact_recon old={exact_r_old*100:.2f}% -> new={exact_r_new*100:.2f}%")

# ============================================================
# EXP 2: Catastrophic Cancellation Stress Sweep on GPU
# ============================================================
print("\n=== EXP 2: CATASTROPHIC CANCELLATION SWEEP ===")
for log_sal in (-3, -4, -5, -6, -7, -8):
    g = torch.Generator(device="cuda").manual_seed(200 - log_sal)
    n_groups = 2048
    x = torch.randn(n_groups, 128, generator=g, device="cuda") * 0.02
    x[:, 0] = -3.0  # negative outlier (classic down_proj / gate_proj pattern)
    h = torch.exp(torch.randn(n_groups, 128, generator=g, device="cuda") * 2.5)
    h[:, 0] = 10.0 ** log_sal
    h = h / h.mean(dim=-1, keepdim=True)

    # Check var_q at f=1.0
    lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
    q = torch.round((x - lo) / (hi - lo + EPS) * 15.0).clamp(0, 15)
    mq = wmean(q, h)
    vq_old = wmean(q * q, h) - mq * mq
    dq = q - mq
    vq_new = wmean(dq * dq, h)

    # Full sweep comparison against FP64 truth
    f_fp64 = torch_sweep(x, h, INT_GRID, 15, torch.float32, centered=True, fp64=True)
    r_fp64 = reconstruct(x, h, f_fp64, 15, torch.float32, centered=True, fp64=True)

    f_old = run_triton_sweep(_sweep_onepass_rhu_kernel, x, h, INT_GRID, 15, False)
    r_old = reconstruct(x, h, f_old, 15, torch.float32, centered=False)

    f_new = run_triton_sweep(_sweep_centered_rne_kernel, x, h, INT_GRID, 15, False)
    r_new = reconstruct(x, h, f_new, 15, torch.float32, centered=True)

    wmse_fp64 = float(wmean((r_fp64.double() - x.double()).square(), h.double()).mean())
    wmse_old = float(wmean((r_old.double() - x.double()).square(), h.double()).mean())
    wmse_new = float(wmean((r_new.double() - x.double()).square(), h.double()).mean())

    neg_or_zero_pct = float((vq_old <= 0).float().mean()) * 100.0
    neg_denom_pct = float((vq_old + EPS <= 0).float().mean()) * 100.0
    exploded_pct = float((r_old.abs().amax(dim=-1) > 10.0).float().mean()) * 100.0
    max_abs_old = float(r_old.abs().max())
    max_abs_new = float(r_new.abs().max())
    max_err_old = float((r_old - r_fp64).abs().max())
    max_err_new = float((r_new - r_fp64).abs().max())

    row = {
        "outlier_saliency_log10": log_sal,
        "n_groups": n_groups,
        "var_q_le_0_pct": round(neg_or_zero_pct, 2),
        "denom_le_0_pct": round(neg_denom_pct, 2),
        "exploded_gt10_pct": round(exploded_pct, 2),
        "max_abs_r_onepass": round(max_abs_old, 3),
        "max_abs_r_centered": round(max_abs_new, 3),
        "max_err_vs_fp64_onepass": round(max_err_old, 4),
        "max_err_vs_fp64_centered": round(max_err_new, 6),
        "wmse_ratio_onepass_vs_fp64": round(wmse_old / max(wmse_fp64, 1e-30), 4),
        "wmse_ratio_centered_vs_fp64": round(wmse_new / max(wmse_fp64, 1e-30), 6),
    }
    results["exp2_cancellation_sweep"].append(row)
    print(f"  h_outlier=1e{log_sal}: var<=0={neg_or_zero_pct:5.1f}%, exploded(|r|>10)={exploded_pct:5.1f}%, max|r| old={max_abs_old:9.2f} vs new={max_abs_new:.3f}, WMSE_ratio old={row['wmse_ratio_onepass_vs_fp64']:.2f}x vs new={row['wmse_ratio_centered_vs_fp64']:.6f}x")

# ============================================================
# EXP 3: Real Open-Weight LLM (Qwen2.5-1.5B) + Real AdamW exp_avg_sq
# ============================================================
print("\n=== EXP 3: REAL OPEN-WEIGHT LLM + REAL ADAMW SALIENCY ===")
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-1.5B"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.train()
    print(f"Loaded {model_id} in {time.time()-t0:.1f}s")

    # Build 15 real technical sequences (512 tokens each) for 15 AdamW steps
    corpus = (
        "Quantization-aware training minimizes expected task loss under low-precision weight constraints. "
        "In transformer decoders, activation outliers and skewed second-moment statistics in AdamW cause "
        "strongly non-uniform per-weight curvature across groups of 128 elements in attention and MLP projections. "
        "When fitting an affine dequantizer via weighted least squares, the empirical variance of quantized codes "
        "can become very small relative to the squared mean code value, exposing floating-point cancellation in "
        "one-pass estimators while centered two-pass estimators preserve non-negativity and full IEEE-754 precision. "
    ) * 64
    ids = tok(corpus, return_tensors="pt", truncation=True, max_length=512).input_ids.cuda()

    # Collect real AdamW exp_avg_sq across decoder projections using manual AdamW v_t accumulation
    # (memory-efficient: accumulate v_t directly in fp32 on CPU after each real backward pass!)
    beta2 = 0.999
    target_layers = [0, 1, 13, 14, 26, 27]  # early, middle, late layers
    v_state = {}
    for name, p in model.named_parameters():
        if any(f"model.layers.{l}." in name for l in target_layers) and name.endswith("_proj.weight"):
            v_state[name] = torch.zeros(p.shape, dtype=torch.float32, device="cpu")

    n_steps = 15
    for step in range(n_steps):
        model.zero_grad(set_to_none=True)
        # Shift sequence slightly each step for realistic gradient diversity
        shift = (step * 17) % 64
        inp = torch.roll(ids, shifts=shift, dims=1)
        out = model(input_ids=inp, labels=inp)
        out.loss.backward()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in v_state and p.grad is not None:
                    g2 = p.grad.detach().float().square().cpu()
                    v_state[name].mul_(beta2).add_(g2, alpha=1.0 - beta2)
    print(f"Accumulated real AdamW exp_avg_sq over {n_steps} steps for {len(v_state)} projections")

    # Audit every group of 128 weights across all 42 audited real projections (INT4, BF16)
    total_groups = 0
    total_f_diff_old = 0
    total_f_diff_new = 0
    total_r_diff_old = 0
    total_r_diff_new = 0
    total_var_rel_err_gt1pct = 0
    total_var_le_0 = 0
    max_var_rel_err = 0.0
    max_sal_ratio = 0.0
    per_proj_worst = []

    for name, p in model.named_parameters():
        if name not in v_state:
            continue
        w = p.detach().to(torch.bfloat16).cuda()
        h_raw = v_state[name].cuda().clamp_min(1e-30)
        wb = w.reshape(-1, 128)
        hb = h_raw.reshape(-1, 128)
        hb = hb / hb.mean(dim=-1, keepdim=True)
        ng = wb.shape[0]
        total_groups += ng
        sal_ratio = float((hb.amax(dim=-1) / hb.amin(dim=-1).clamp_min(1e-30)).max())
        max_sal_ratio = max(max_sal_ratio, sal_ratio)

        # Check variance cancellation at f=1.0
        xf = wb.float()
        lo, hi = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
        q = torch.round((xf - lo) / (hi - lo + EPS) * 15.0).clamp(0, 15)
        mq = wmean(q, hb)
        vq_old = wmean(q * q, hb) - mq * mq
        dq = q - mq
        vq_new = wmean(dq * dq, hb)
        rel_err = ((vq_old - vq_new).abs() / vq_new.clamp_min(1e-12))
        n_le0 = int((vq_old <= 0).sum())
        n_gt1 = int((rel_err > 0.01).sum())
        m_re = float(rel_err.max())
        total_var_le_0 += n_le0
        total_var_rel_err_gt1pct += n_gt1
        max_var_rel_err = max(max_var_rel_err, m_re)

        # Triton vs PyTorch parity on real weights + real AdamW saliency (process in chunks of 16384 groups)
        f_diff_o = f_diff_n = r_diff_o = r_diff_n = 0
        for s in range(0, ng, 16384):
            wc = wb[s:s+16384]
            hc = hb[s:s+16384]
            f_ref = torch_sweep(wc, hc, INT_GRID, 15, torch.bfloat16, centered=True)
            f_o = run_triton_sweep(_sweep_onepass_rhu_kernel, wc, hc, INT_GRID, 15, True)
            f_n = run_triton_sweep(_sweep_centered_rne_kernel, wc, hc, INT_GRID, 15, True)
            f_diff_o += int((f_o != f_ref).sum())
            f_diff_n += int((f_n != f_ref).sum())
            r_ref = reconstruct(wc, hc, f_ref, 15, torch.bfloat16, centered=True)
            r_o = reconstruct(wc, hc, f_o, 15, torch.bfloat16, centered=False)
            r_n = reconstruct(wc, hc, f_n, 15, torch.bfloat16, centered=True)
            r_diff_o += int((r_o != r_ref).any(dim=-1).sum())
            r_diff_n += int((r_n != r_ref).any(dim=-1).sum())
        total_f_diff_old += f_diff_o
        total_f_diff_new += f_diff_n
        total_r_diff_old += r_diff_o
        total_r_diff_new += r_diff_n
        per_proj_worst.append({
            "projection": name, "n_groups": ng,
            "max_saliency_ratio": round(sal_ratio, 1),
            "var_le_0": n_le0, "var_rel_err_gt1pct": n_gt1, "max_var_rel_err": round(m_re, 5),
            "f_mismatch_old": f_diff_o, "f_mismatch_new": f_diff_n,
        })

    per_proj_worst.sort(key=lambda d: -d["max_var_rel_err"])
    results["exp3_real_llm"] = {
        "model": model_id,
        "adamw_steps": n_steps,
        "audited_projections": len(v_state),
        "total_groups_128": total_groups,
        "max_saliency_ratio": round(max_sal_ratio, 1),
        "var_q_le_0_groups": total_var_le_0,
        "var_rel_err_gt1pct_groups": total_var_rel_err_gt1pct,
        "max_var_rel_err": round(max_var_rel_err, 6),
        "f_mismatch_onepass_rhu": total_f_diff_old,
        "f_mismatch_centered_rne": total_f_diff_new,
        "recon_mismatch_onepass_rhu": total_r_diff_old,
        "recon_mismatch_centered_rne": total_r_diff_new,
        "f_match_pct_onepass_rhu": round(100.0 * (1.0 - total_f_diff_old / total_groups), 4),
        "f_match_pct_centered_rne": round(100.0 * (1.0 - total_f_diff_new / total_groups), 4),
        "top5_worst_projections": per_proj_worst[:5],
    }
    print(f"  Audited {total_groups:,} real groups across {len(v_state)} projections:")
    print(f"    max saliency ratio={max_sal_ratio:.1e}, var_q<=0={total_var_le_0}, var_rel_err>1%={total_var_rel_err_gt1pct}, max_var_rel_err={max_var_rel_err:.4e}")
    print(f"    f_mismatch: old={total_f_diff_old:,} ({results['exp3_real_llm']['f_match_pct_onepass_rhu']}%) -> new={total_f_diff_new:,} ({results['exp3_real_llm']['f_match_pct_centered_rne']}%)")
    print(f"    recon_mismatch: old={total_r_diff_old:,} -> new={total_r_diff_new:,}")
    del model
    torch.cuda.empty_cache()
except Exception as e:
    print("EXP 3 error:", repr(e))
    results["exp3_real_llm"] = {"error": repr(e)}

# ============================================================
# EXP 4: Triton Kernel Latency Benchmark on Real GPU
# ============================================================
print("\n=== EXP 4: TRITON KERNEL LATENCY BENCHMARK ===")
shapes = [
    ("4096x4096 (Llama-8B Q/O)", 4096, 4096),
    ("4096x14336 (Llama-8B MLP)", 4096, 14336),
    ("8192x8192 (Llama-70B Q/O)", 8192, 8192),
]
for label, rows, cols in shapes:
    n_groups = (rows * cols) // 128
    w = (torch.randn(n_groups, 128, device="cuda") * 0.02).to(torch.bfloat16)
    h = torch.exp(torch.randn(n_groups, 128, device="cuda") * 2.0)
    h = h / h.mean(dim=-1, keepdim=True)

    # Warmup
    for _ in range(30):
        _ = run_triton_sweep(_sweep_onepass_rhu_kernel, w, h, INT_GRID, 15, True)
        _ = run_triton_sweep(_sweep_centered_rne_kernel, w, h, INT_GRID, 15, True)
    torch.cuda.synchronize()

    iters = 100
    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s1.record()
    for _ in range(iters):
        _ = run_triton_sweep(_sweep_onepass_rhu_kernel, w, h, INT_GRID, 15, True)
    e1.record()
    torch.cuda.synchronize()
    ms_old = s1.elapsed_time(e1) / iters

    s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s2.record()
    for _ in range(iters):
        _ = run_triton_sweep(_sweep_centered_rne_kernel, w, h, INT_GRID, 15, True)
    e2.record()
    torch.cuda.synchronize()
    ms_new = s2.elapsed_time(e2) / iters

    overhead_pct = (ms_new - ms_old) / ms_old * 100.0
    row = {
        "shape": label, "rows": rows, "cols": cols, "n_groups": n_groups,
        "onepass_rhu_ms": round(ms_old, 4),
        "centered_rne_ms": round(ms_new, 4),
        "overhead_pct": round(overhead_pct, 2),
        "throughput_Mgroups_s_centered": round((n_groups / (ms_new * 1e-3)) / 1e6, 3),
    }
    results["exp4_triton_latency"].append(row)
    print(f"  {label}: old={ms_old:.3f} ms vs new={ms_new:.3f} ms ({overhead_pct:+.2f}%)")

with open("gpu_audit_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved gpu_audit_results.json successfully.")
