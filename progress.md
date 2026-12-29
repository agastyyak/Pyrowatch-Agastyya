# PyroWatch: Subseasonal Wildfire Forecasting (`Res-U-TAE` LOYO)

## Overview
- **Goal:** Predict the weekly probability of burned area **> 1 km²** (GlobFire, `2001–2021`, July–October) over Sumatra and Kalimantan at **2–6 week lead times**.
- **Validation:** Leave-One-Year-Out (LOYO) cross-validation using 21 folds (`18` train, `2` val, `1` test year per fold).
- **Metric:** Pooled Brier Skill Score (**BSS**) relative to climatology (`BSS = 0` matches historical averages; higher is better).
- **Inputs:** 14 normalized ERA5/LRA5 atmospheric and land variables, 2 normalized ocean indices (`Niño-3.4`, `IOD`), binary fire history, and 5 static context channels (lead time, seasonal sin/cos, burnable mask, `logit(climatology)`).

## Residual Shortcutting
Normally, a neural network has to rebuild the entire fire forecast from scratch at every step, which makes it easy to lose track of useful information or overreact to noise. Residual shortcuts give the model a direct fast track to carry forward what it already knows, so it only has to learn the **small adjustments**.

We added three of these shortcuts:

- **Internal block shortcuts (encoder & decoder):** At each processing stage, the model passes its starting notes straight through to the end of that step and only adds refinements on top. This keeps the learning process steady and prevents earlier details from getting diluted.
- **A "volume dial" for past weeks (temporal attention skip):** When looking back over multiple weeks of history, the model starts by trusting **only the most recent week**. A learnable dial initialized at `0` slowly turns up older weeks only if they actually improve accuracy on unseen years. This stopped the sharp accuracy drop that used to happen when feeding in 12 weeks of history.
- **Starting from historical averages (output shortcut):** Instead of guessing blindly at first, the model begins with the long-term seasonal average for each location and week, then learns only the shifts caused by current weather and ocean conditions.
- **Gaussian input noise test:** We tried adding a small amount of random noise (`σ = 0.05`) to the weather inputs during training to see if it helped the model generalize. It slightly lowered accuracy on `h2` (`20.6% → 11.9%` BSS vs. `21.4% → 13.5%` without noise), so the final runs use clean inputs.
- **Equal-weight ensemble:** We averaged the predicted probabilities across the `h2`, `h4`, and `h12` models with no extra training (`p_ens = (p_h2 + p_h4 + p_h12) / 3`). Because the three history lengths miss different years, averaging them smooths out individual mistakes.

## Res-U-TAE Performance by History Length (LOYO, Jul–Oct `2001–2021`)

| Lead | `Res-U-TAE (h2)` | `Res-U-TAE (h4)` | `Res-U-TAE (h12)` | Equal-Weight Ensemble (`h2+h4+h12`) |
| :--- | :---: | :---: | :---: | :---: |
| **2 weeks** | 21.4% | 20.6% | 20.1% | **21.8%** |
| **3 weeks** | 18.6% | 18.5% | 17.7% | **19.5%** |
| **4 weeks** | 16.5% | 17.0% | 16.2% | **17.8%** |
| **5 weeks** | 15.0% | 15.9% | 15.1% | **16.6%** |
| **6 weeks** | 13.5% | 14.4% | 13.8% | **15.3%** |

## Final Ensemble vs. U-Net (`h2`) (Pooled BSS)

| Lead | `Res-U-TAE` Ensemble (`h2+h4+h12`) | `U-Net (h2)` | Gain (Ensemble vs. U-Net) |
| :--- | :---: | :---: | :---: |
| **2 weeks** | **21.8%** | 19.8% | **+2.0 pp** |
| **3 weeks** | **19.5%** | 17.5% | **+2.0 pp** |
| **4 weeks** | **17.8%** | 15.7% | **+2.1 pp** |
| **5 weeks** | **16.6%** | 14.3% | **+2.3 pp** |
| **6 weeks** | **15.3%** | 12.7% | **+2.6 pp** |

## Final Ensemble vs. Baselines (Pooled BSS)

| Lead | `Res-U-TAE` Ensemble (`h2+h4+h12`) | LR (`Niño-3.4 + IOD`) | Climatology | 4-wk Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **2 weeks** | **21.8%** | 5.1% | 0.0% | -6.4% |
| **3 weeks** | **19.5%** | 4.6% | 0.0% | -21.2% |
| **4 weeks** | **17.8%** | 4.2% | 0.0% | -31.9% |
| **5 weeks** | **16.6%** | 3.9% | 0.0% | -40.2% |
| **6 weeks** | **15.3%** | 3.6% | 0.0% | -47.0% |

## Key Takeaways
- Residual shortcuts fixed the long-history drop: `h12` jumped from `12.7% → 20.1%` at 2 weeks and `7.1% → 13.8%` at 6 weeks compared to the plain `U-TAE`.
- `h2` performs best at short leads (`2–3w`), `h4` performs best at longer leads (`4–6w`), and the **equal-weight ensemble (`21.8% → 15.3%` BSS)** beats every single model and baseline at every lead.

## Quick Run
```bash
# Train all 21 LOYO folds and combine (repeat with --history 4 and --history 12)
nohup bash -c 'seq 2001 2021 | xargs -P 7 -I {} python train_utae_res_loyo.py --history 2 --folds {} && python train_utae_res_loyo.py --history 2 --combine' > utae_res_h2.log 2>&1 &
