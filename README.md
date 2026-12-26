# Numerical Stability and Rounding Parity in Saliency-Weighted Affine QAT

An independent IEEE-754 floating-point analysis and reproducible benchmark suite examining two silent numerical failure modes in saliency-weighted affine least-squares quantization-aware training (QAT) and its fused Triton clipping-range sweep kernels:

1. **Catastrophic cancellation in one-pass weighted variance/covariance (`E[q^2] - E[q]^2`)**: Under skewed per-weight saliency (such as AdamW `exp_avg_sq`) and outlier-bearing weight groups of size 128, FP32 one-pass variance collapses to `<= 0` in up to **74.9%** of groups (INT2) and **33.0%** of groups (INT4), amplifying reconstructed weights from `|x| <= 3.0` to **`|r| = 20,323.3`** (**658.3x** higher weighted MSE than FP64) and amplifying autograd weight gradients by **26,273.6x**.
2. **Rounding-mode mismatch between Triton (`tl.floor(u + 0.5)`, round-half-up) and PyTorch (`torch.round(u)`, round-to-nearest-even)**: Because BF16 weights have only 7 mantissa bits, exact half-integer coordinates occur frequently during clipping sweeps—causing **21.83%** of INT2, **9.30%** of INT3, and **9.45%** of INT4 BF16 groups to produce divergent integer codes between the CUDA search kernel and the PyTorch reconstruction pass.

Both issues are eliminated with zero asymptotic overhead by switching to the **centered two-pass estimator** (`dq = q - E[q]`, `dx = x - E[x]`, `Var(q) = E[dq^2] >= 0`) and aligning Triton rounding to IEEE-754 round-to-nearest-even (`tl.extra.cuda.libdevice.rint`) with a clamped saliency sum (`tl.maximum(sum_h, eps)`).

---

## 1. IEEE-754 Root-Cause Analysis

### 1.1 Why One-Pass `E[q^2] - E[q]^2` Fails in FP32

Consider a 128-element weight group quantized to unsigned integer codes `q in {0, ..., qmax}` with non-negative saliency weights `h` normalized to mean 1 (`sum(h) = 128`). Suppose 127 weights collapse onto `q = qmax` (for example, in a group containing a single large negative outlier mapped to `q = 0`) and the outlier carries relative saliency `w_0 = h_0 / sum(h)`:

- The exact weighted variance is:
  `Var_h(q) = w_0 * (1 - w_0) * qmax^2`
- For INT4 (`qmax = 15`) and `w_0 = 1e-7`: `Var_h(q) ~= 2.25e-5`.
- However, both `E[q^2]` and `E[q]^2` lie near `qmax^2 = 225.0`, where **1 ULP in IEEE-754 FP32 is `2^-16 = 1.526e-5`**—more than **1,500x larger than `eps = 1e-8`**.
- Consequently, `E[q^2] - E[q]^2` cancels to `0.0` or becomes **negative** (down to `-9.15e-5`), while `Cov_h(q, x) = E[q*x] - E[q]E[x]` remains non-zero because `|E[q*x]|` is orders of magnitude smaller than `225`.
- Dividing `Cov_h(q, x)` by `var_q + eps ~= 1e-8` (or a negative value) explodes the fitted slope `s` by `10^3 - 10^4x` and can flip its sign.

### 1.2 The Centered Two-Pass Fix

```python
mean_q, mean_x = wmean(q, h), wmean(x, h)
dq, dx = q - mean_q, x - mean_x
var_q = wmean(dq * dq, h)        # Guaranteed >= 0 in IEEE-754 (sum of non-negative terms)
cov_qx = wmean(dq * dx, h)
r = (cov_qx / (var_q + eps)) * dq + mean_x
```

In a fused Triton kernel (`src/triton_sweep.py`), `dx = x - mean_x` is hoisted outside the 15-factor clipping loop and `dq = q - mean_q` is already needed to form `r = s * dq + mean_x`, so centering requires **zero extra global memory traffic** and keeps all reductions in warp registers.

---

## 2. Empirical Results (Deterministic Audit, `group_size = 128`)

All numbers below are generated deterministically by `scripts/run_cpu_audit.py` and stored in `results/cpu_audit_results.json` (PyTorch `2.14.1+cpu`, `N = 1,024` groups per cell, `18,432` total groups across INT2/INT3/INT4, compared against FP64 ground truth).

### 2.1 Catastrophic Cancellation Sweep (INT4, `qmax = 15`, true `|x| <= 3.0`)

| Outlier Saliency (`h_0`) | `var_q <= 0` (One-Pass) | `denom <= 0` (One-Pass) | Exploded `|r| > 10` | `max |r|` One-Pass | `max |r|` Centered | `max |r - r_fp64|` One-Pass | `max |r - r_fp64|` Centered | WMSE / FP64 (One-Pass) | WMSE / FP64 (Centered) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1e-3` | 1.66% | 0.88% | 1.37% | **20323.32** | 3.000 | 20320.32 | 2.00e-6 | **658.29x** | **1.000000x** |
| `1e-4` | 22.95% | 12.30% | 10.45% | **14939.34** | 2.999 | 14936.35 | 9.00e-6 | **502.91x** | **1.000000x** |
| `1e-5` | 29.49% | 16.99% | 12.01% | **1151.12** | 2.993 | 1148.13 | 2.37e-4 | **1.69x** | **1.000000x** |
| `1e-6` | 30.76% | 18.95% | 10.35% | **111.75** | 2.926 | 108.90 | 6.00e-4 | **1.00x** | **1.000000x** |
| `1e-7` | 33.01% | 20.02% | 7.13% | **89.38** | 2.505 | 88.47 | 1.15e-3 | **1.00x** | **1.000000x** |
| `1e-8` | 32.62% | 21.39% | 6.35% | **134.13** | 1.387 | 134.21 | 4.12e-4 | **1.00x** | **1.000000x** |

Across **all 18 regimes (INT2, INT3, INT4 x 6 saliency levels = 18,432 groups)**:
- **Centered two-pass:** `0.00%` non-positive variance, `0.00%` exploded groups, `WMSE / FP64 = 1.000000x` in every single cell, worst error vs FP64 `1.16e-3`.
- **One-pass:** up to `74.90%` non-positive variance (INT2), `36.62%` exploded groups (INT2), peak `|r| = 20,323.32` (INT4), and `658.29x` higher weighted MSE than FP64.

![Peak Reconstructed Weight Magnitude](results/figures/fig1_cancellation_explosion.svg)

![Non-Positive One-Pass Variance Rate](results/figures/fig2_nonpositive_variance.svg)

### 2.2 Autograd Gradient Conditioning (Differentiable Affine Refit)

When `fit_affine` is used inside an autograd graph (e.g., differentiable least-squares QAT refits), one-pass cancellation corrupts backward gradients through `1 / (var_q + eps)`:
- **One-pass `max |grad|`:** `128`
- **Centered `max |grad|`:** `0.004872`
- **Spurious gradient amplification:** **`26273.6x`**

### 2.3 Rounding-Mode Mismatch: Round-Half-Up vs Round-to-Nearest-Even (`N = 4,096` Groups)

| Bit Width | Dtype | Groups with `>= 1` Divergent Code | Code Mismatch Rate | Groups Selecting Different Clip Factor `f` | Clip-Factor Mismatch Rate |
|---:|:---:|---:|---:|---:|---:|
| INT2 | `bf16` | 894 / 4096 | **21.83%** | 34 / 4096 | 0.830% |
| INT2 | `fp32` | 0 / 4096 | **0.00%** | 0 / 4096 | 0.000% |
| INT3 | `bf16` | 381 / 4096 | **9.30%** | 6 / 4096 | 0.146% |
| INT3 | `fp32` | 1 / 4096 | **0.02%** | 0 / 4096 | 0.000% |
| INT4 | `bf16` | 387 / 4096 | **9.45%** | 6 / 4096 | 0.146% |
| INT4 | `fp32` | 1 / 4096 | **0.02%** | 0 / 4096 | 0.000% |

![BF16 Rounding Mismatch](results/figures/fig3_bf16_rounding_mismatch.svg)

---

## 3. Repository Layout & Reproduction

```text
src/
  affine_quant.py              # One-pass vs centered affine fit, RHU vs RNE, FP32/FP64 clip sweep
  triton_sweep.py              # Fused CUDA Triton kernels (onepass+RHU vs centered+RNE)
scripts/
  run_cpu_audit.py             # Deterministic CPU benchmark (generates results/cpu_audit_results.json)
  run_gpu_audit.py             # CUDA + Triton parity, real LLM + AdamW saliency & latency benchmark
tests/
  test_numerical_stability.py  # Unit test suite covering cancellation, non-negativity, RNE/RHU, autograd
results/
  cpu_audit_results.json
  figures/
```

### Run Locally

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 scripts/run_cpu_audit.py
```

On a CUDA + Triton GPU, run the full kernel parity, real open-weight LLM AdamW saliency audit, and CUDA-event latency benchmark:

```bash
python3 scripts/run_gpu_audit.py
```

## License

MIT — see `LICENSE`.
