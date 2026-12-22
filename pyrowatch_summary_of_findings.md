# Summary of Findings
---

## 1. Continuous Target (`log1p` % Burned): GlobFire vs. GFED5.1

To test target sensitivity against Maryam's GFED5.1 run, the baseline `h2` U-Net (`base 16`, `LR = 1e-3`, `wd = 1e-2`, `dropout = 0.2`) was trained on GlobFire using the same continuous target (`log1p(burned_frac / 0.01)` = `log1p(% burned)`) and masked MSE loss over July–October burnable cells (`burned_km2 > 1.0`).

| Metric (Jul–Oct, `log1p(% burned)`) | GlobFire (`2001–2021`, `n = 40,358`) | GFED5.1 (`2002–2021`, `n = 42,404`) |
| :--- | :---: | :---: |
| **Pooled MSE skill (2w → 6w)** | **27.1% → 23.9% → 23.4% → 22.8% → 19.9%** | 21.7% → 22.7% → 25.4% → **26.3%** → 24.3% |
| **Unweighted mean, 2002–2021 (2w / 6w)** | 15.9% / 15.9% | **16.5% / 21.9%** |
| **Median, 2002–2021 (2w / 6w)** | **31.9% / 28.9%** | 19.2% / 18.8% |
| **Years > climatology (2w → 6w)** | **17 → 14 / 21** | 13 → 15 → 14 → 15 → 13 / 20 |
| **Worst single year (2w / 6w)** | `-305.5%` (`2018`) / `-161.3%` (`2018`) | **`-80.4%`** (`2018`) / **`-20.2%`** (`2012`) |
| **Best single year (2w / 6w)** | **`+95.3%`** (`2020`) / **`+91.7%`** (`2020`) | `+79.1%` (`2020`) / `+73.4%` (`2020`) |
| **Mean target / clim MSE** | 0.0116 / 0.0029 | 0.0270 / 0.0046 |
| **Persistence MSE skill (2w → 6w)** | `+2.9%` → `-33.8%` | `+2.7%` → `-34.7%` |

**Key Takeaways**
* **Lead-time shape:** GlobFire skill starts higher and decays cleanly (`27.1% → 19.9%`), consistent with daily observed burn dates (`IDate`). GFED5.1 rises from `21.7%` to `26.3%` at 5w because monthly burned area is disaggregated by daily emissions, linking weeks within each month.
* **Outlier sensitivity under MSE:** Squared error severely amplifies over-predictions in moderate GlobFire years (`2018`: `-305.5%` at 2w / `-335.3%` at 3w; `2012`: `-143.5%` at 2w) and inflates near-zero quiet years (`2020`: `+95.3%`; `2021`: `+89.3%`).
* **Primary target decision:** Binary probability (`P(burned > 1 km²)`, BCE / BSS) is directly actionable for threshold-based detecting and is more stable than continuous probability

<!-- PLACEHOLDER: Insert Plot 1a — Pooled MSE skill vs. lead time (2–6w) for GlobFire vs. GFED5.1 log1p U-Net and persistence -->
<!-- PLACEHOLDER: Insert Plot 1b — Per-year MSE skill bar chart (2001–2021) highlighting quiet-year inflation (2020/2021) and 2012/2018 outliers -->
<!-- PLACEHOLDER: Insert Plot 1c — Train vs. validation MSE loss curves across LOYO folds -->

---

## 2. U-TAE vs. U-Net on Binary Probability (Brier Skill Score)

All models below use the exact same GlobFire `> 1 km²` binary target, unweighted BCE loss, `18 train / 2 val / 1 test` LOYO split (`2001–2021`), and July–October burnable-cell mask (`n = 40,358`, `fire_rate = 0.1598`, `brier_climatology = 0.0995`).

| Model | 2w | 3w | 4w | 5w | 6w | Years > clim (2w → 6w) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net (`h2`)** | **19.8%** | **17.5%** | **15.7%** | **14.3%** | **12.7%** | 18 → 14 / 21 |
| **U-TAE (`h2`)** | 18.5% | 16.8% | 15.3% | 13.8% | 12.3% | 16 → 15 / 21 |
| **U-TAE (`h4`)** | 15.3% | 14.3% | 13.4% | 12.3% | 10.8% | 17 → 13 / 21 |
| **U-TAE (`h12`)** | 12.7% | 11.1% | 9.6% | 8.5% | 7.1% | 14 → 13 / 21 |

**Key Takeaways**
* **U-Net (`h2`) outperforms U-TAE at every lead:** At `h2`, U-TAE trails U-Net by `0.4–1.3` percentage points across 2–6 weeks.
* **Longer history consistently hurts skill:** Extending U-TAE from `h2 → h4 → h12` causes a monotonic drop of `5.2–5.8` pp across every lead. Deep soil moisture (`swvl2`, `swvl3`), vegetation (`lai`), and ENSO/IOD anomalies already encode months of memory, so extra lags add noise to overfit on 18 training years and drop more early-year training windows.
* **Fold-level regressions:** Losses at `h4` and `h12` were concentrated in quiet and moderate years (e.g., `2001` fell to `-31.8% / -53.3%` at `h4` and `-30.9% / -37.8%` at `h12`; `2017` flipped from `+23.2%` at `h2` to `-18.3%` at `h12`).

<!-- PLACEHOLDER: Insert Plot 2a — Pooled BSS vs. lead time (2–6w) for U-Net (h2) and U-TAE (h2, h4, h12) -->
<!-- PLACEHOLDER: Insert Plot 2b — Per-year BSS heatmap or grouped bar chart comparing U-Net (h2) vs. U-TAE history lengths -->

---

## 3. Logistic Regression Baseline (Climatology + Niño-3.4 + IOD)

### Justification & Literature Context
Climatology only captures typical seasonal timing and gives the same probability in a wet La Niña (`2020`) as a strong El Niño (`2015`). Adding a two-index logistic regression baseline separates **seasonal climate signal** from **true subseasonal ML value-add**, testing whether local weather, soil/vegetation memory, recent fire, and 2D spatial convolutions beat two global SST indices.

* **Halim et al. (2026)** (*JEPIN*, West Kalimantan): Benchmarks logistic regression with lagged fire counts, ONI, and seasonality against climatology and XGBoost.
* **Preisler & Westerling (2007)** (*J. Appl. Meteorol. Climatol.*): Classic grid-cell probabilistic fire framework using logistic regression with climate indices against location-month climatology.
* **Nurdiati et al. (2022)** (*Model. Earth Syst. Environ.*): Demonstrates both ENSO (Niño-3.4) and IOD (DMI) govern dry-spell and hotspot sensitivity across Sumatra and Kalimantan.
* **Nikonovas et al. (2022)** (*NHESS*, *ProbFire*): Establishes LOYO CV with Brier score and reliability evaluation over Indonesia.

### How It Works
Implemented in `baseline_logistic_loyo.py` using pure-NumPy Newton-Raphson (IRLS) with a fixed climatology offset and small L2 regularization (`1e-4`), minimizing the same unweighted BCE loss on the exact same 18-train / 2-val / 1-test LOYO splits (`2001–2021`):

$$\text{logit}\,P(\text{burned}_{t+L} > 1\text{ km}^2) = \text{logit}(\text{clim}_{w(t+L)}) + \beta_{0,L} + \beta_{1,L}\,\text{nino34}_t + \beta_{2,L}\,\text{iod}_t$$

### Comparison Against All Models (GlobFire Binary, `2001–2021`, Jul–Oct)

| Model | 2w | 3w | 4w | 5w | 6w | Years > clim (2w → 6w) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net (`h2`)** | **19.8%** | **17.5%** | **15.7%** | **14.3%** | **12.7%** | 18 → 14 / 21 |
| **U-TAE (`h2`)** | 18.5% | 16.8% | 15.3% | 13.8% | 12.3% | 16 → 15 / 21 |
| **U-TAE (`h4`)** | 15.3% | 14.3% | 13.4% | 12.3% | 10.8% | 17 → 13 / 21 |
| **U-TAE (`h12`)** | 12.7% | 11.1% | 9.6% | 8.5% | 7.1% | 14 → 13 / 21 |
| **LR (Niño-3.4 + IOD)** | 5.1% | 4.6% | 4.2% | 3.9% | 3.6% | 15 → 15 / 21 |
| **Persistence (4-week)** | -6.4% | -21.2% | -31.9% | -40.2% | -47.0% | — |

**Key Takeaways**
* **U-Net adds substantial signal beyond ENSO/IOD:** Beats LR by **+14.7 pp at 2w** down to **+9.1 pp at 6w** (winning **18/21** years at 2w and **15/21** at 6w). Even `U-TAE (h12)` outperforms LR in `12/21` years at 2w.
* **`2015` outlier caveat:** LR extrapolated extreme SST anomalies in `2015` (`-70.6% → -59.2%`), depressing its pooled score. Excluding `2015`, LR's unweighted mean rises to `10.1% → 7.5%` (median across all 21 years: `5.5% → 3.4%`), meaning the U-Net still adds roughly **+9.6–10.0 pp at 2w** and **+5.0–5.3 pp at 6w**.
* **Ordinary years remain hard for both:** In the 7 ordinary-fire years, LR averages `-2.1% → -1.6%` and U-Net (`h2`) averages `+0.6% → -4.0%`, pointing to genuinely low predictability in neutral seasons.
* **Where LR beats U-Net:** LR stayed steady or positive in every deep negative U-Net miss—`2001` (`+12.8%` vs. `-7.7%` at 2w; `+5.9%` vs. `-32.7%` at 6w), `2018` (`-2.8%` vs. `-16.2%` at 2w; `+0.1%` vs. `-23.0%` at 6w), and `2007` (`-2.3%` vs. `-8.9%` at 2w)—suggesting a simple **U-Net + LR blend** may stabilize those folds.

<!-- PLACEHOLDER: Insert Plot 3a — Full BSS vs. lead time curve (U-Net h2, U-TAE h2/h4/h12, LR baseline, Persistence) -->
<!-- PLACEHOLDER: Insert Plot 3b — Paired per-year BSS difference (U-Net h2 minus LR baseline) showing 2015 LR collapse and 2001/2018 U-Net misses -->
<!-- PLACEHOLDER: Insert Plot 3c — Mean BSS by fire-rate tertile (quiet / ordinary / big) comparing U-Net (h2) vs. LR baseline -->

**Potential Future Steps**
The performance of U-TAE can be improved a lot, as we have to consider different things with respect to U-TAE. We can add:
- Residual shortcutting (lets attention summarize history but doesn’t disregard current conditions)
- Use separate variable + temporal attention (avoids forcing one spatial map to assign identical weights to variables that may change at different paces)
- Introduce gaussian noise to normalized input (used in the paper that introduced L-TAE)

