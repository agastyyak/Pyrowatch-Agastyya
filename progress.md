# PyroWatch — Subseasonal Wildfire Forecasting (`Res-U-TAE` LOYO)

## Overview
- **Goal:** Predict weekly probability of burned area **> 1 km²** (GlobFire, `2001–2021`, July–October) over Sumatra/Kalimantan at **2–6 week lead times**.
- **Validation:** Leave-One-Year-Out (LOYO) cross-validation — 21 folds (`18` train, `2` val, `1` test year per fold).
- **Metric:** Pooled Brier Skill Score (**BSS**) relative to climatology (`BSS = 0` equals climatology; higher is better).
- **Inputs:** 14 normalized ERA5/LRA5 atmospheric & land variables, 2 normalized SST indices (`Niño-3.4`, `IOD`), binary fire history, and 5 static context channels (lead, seasonal sin/cos, burnable mask, `logit(climatology)`).

## What Was Done (Residual Shortcutting — Conceptually)
Rather than forcing the network to relearn fire risk from scratch at every step, three residual shortcuts let it learn **small corrections** on top of stable baselines:

- **Internal `ResBlock` shortcuts (encoder & decoder):** Each conv block adds its input directly to its output (`GELU(conv(x) + skip(x))`), improving gradient flow and helping each spatial block refine features instead of rebuilding them.
- **Gated `LTAE2d` bottleneck skip:** Around the temporal attention layer, the model outputs `x_last + res_scale * attn_out`, where `res_scale` is a learnable scalar initialized at **`0`**. It starts by trusting only the latest week and gradually mixes in multi-week attention only when it improves validation loss. This stopped the overfitting collapse previously seen on longer histories (`h12`).
- **Output climatology-logit residual:** The final `1×1` conv is zero-initialized and added to `logit(climatology)` before `sigmoid`, so training begins at climatology and only learns deviations.
- **Gaussian input noise ablation:** Tested adding `σ = 0.05` training-time noise to normalized continuous inputs (from the L-TAE paper) on `h2`. It slightly reduced skill (`20.6% → 11.9%` BSS vs. `21.4% → 13.5%` clean), so the final runs keep clean inputs.
- **Equal-weight ensemble:** Averaged the saved probability predictions across `h2`, `h4`, and `h12` with zero extra training (`p_ens = (p_h2 + p_h4 + p_h12) / 3`), canceling out single-history misses in different years.

## Res-U-TAE Performance by History Length (LOYO, Jul–Oct `2001–2021`)

| Lead | `Res-U-TAE (h2)` | `Res-U-TAE (h4)` | `Res-U-TAE (h12)` | Equal-Weight Ensemble (`h2+h4+h12`) |
| :--- | :---: | :---: | :---: | :---: |
| **2 weeks** | 21.4% | 20.6% | 20.1% | **21.8%** |
| **3 weeks** | 18.6% | 18.5% | 17.7% | **19.5%** |
| **4 weeks** | 16.5% | 17.0% | 16.2% | **17.8%** |
| **5 weeks** | 15.0% | 15.9% | 15.1% | **16.6%** |
| **6 weeks** | 13.5% | 14.4% | 13.8% | **15.3%** |

## Final Ensemble vs. Baselines (Pooled BSS)

| Lead | `Res-U-TAE` Ensemble (`h2+h4+h12`) | LR (`Niño-3.4 + IOD`) | Climatology | 4-wk Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **2 weeks** | **21.8%** | 5.1% | 0.0% | -6.4% |
| **3 weeks** | **19.5%** | 4.6% | 0.0% | -21.2% |
| **4 weeks** | **17.8%** | 4.2% | 0.0% | -31.9% |
| **5 weeks** | **16.6%** | 3.9% | 0.0% | -40.2% |
| **6 weeks** | **15.3%** | 3.6% | 0.0% | -47.0% |

## Key Takeaways
- Residual shortcuts eliminated the history-length collapse (`h12` jumped from `12.7% → 20.1%` at 2w and `7.1% → 13.8%` at 6w vs. plain `U-TAE`).
- `h2` is strongest at short leads (`2–3w`), `h4` leads at longer leads (`4–6w`), and the **equal-weight ensemble (`21.8% → 15.3%` BSS)** beats every single model and baseline across all leads.

## Quick Run
```bash
# Train all 21 LOYO folds and combine (repeat with --history 4 and --history 12)
nohup bash -c 'seq 2001 2021 | xargs -P 7 -I {} python train_utae_res_loyo.py --history 2 --folds {} && python train_utae_res_loyo.py --history 2 --combine' > utae_res_h2.log 2>&1 &
