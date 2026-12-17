# PyroWatch: subseasonal fire probability forecasts for Sumatra and Kalimantan

## Overview
We predict the **probability that more than 1 km² burns in a 1.5° grid cell (about 165 × 165 km) during a given week, 2 to 6 weeks ahead**.

- Region: Sumatra and Kalimantan (11 × 18 grid cells; the 128 cells where fire occurs are scored)
- Time step: weekly (Monday start); lead times of 2, 3, 4, 5 and 6 weeks
- Target: GlobFire burned area, yes/no (more than 1 km² in the cell-week)
- Scored on the July–October fire season, 2001–2021

## Files
Run in this order. Steps 1–2 (targets) and 3 (inputs) are independent.

| Step | File | What it does |
|---|---|---|
| 1 | `globfire.ipynb` | Downloads GlobFire final and daily fire perimeters for the Indonesia box from Google Earth Engine (2000–2021). Saves one GeoParquet file per year to `<your bucket>/globfire/`. Ends with a check that `IDate` is the day each patch burned. |
| 2 | `globfire_to_weekly_grid.py` | Splits each daily burned patch between the 1.5° cells it touches and sums by week. Writes `targets_globfire_weekly.zarr` (`burned_km2`, `burned_frac`, `burned`, `new_fires`). Weeks outside the GlobFire record are missing, not zero. Run with `!python globfire_to_weekly_grid.py` (years run in parallel). |
| 3 | `prep_chaosbench_weekly_leap.py` | Reads the daily global ChaosBench files (16 days at a time), cuts them to the Indonesia box, keeps the chosen variables, computes ocean-temperature averages for the El Niño and Indian Ocean Dipole boxes, and averages to Monday-start weeks. Writes `weekly.zarr`. Saves each month as it goes, so a stopped run restarts cheaply. Run with `nohup python prep_chaosbench_weekly_leap.py > prep.log 2>&1 &`. |
| 4 | `train_unet_loyo.py` | Trains and evaluates the U-Net with leave-one-year-out cross-validation and prints the results tables. |

## Data download and processing
**Inputs (ChaosBench).** We use Cristiar's copy on LEAP at `gs://leap-persistent/cristiarsamosir/chaosbench/` (ERA5, LRA5 and ORAS5, daily, 1.5°, 2000–2021), so nothing needs downloading. Step 3 reduces it to `weekly.zarr`:
- ERA5: humidity and winds (q, u, v) at 850 and 700 hPa
- LRA5: precipitation (weekly sum), soil moisture (3 layers), 2 m temperature and dewpoint, leaf area index (high and low vegetation)
- ORAS5: sea surface temperature, used for the Niño-3.4 and Indian Ocean Dipole indices (computed over the full ocean boxes before cutting to Indonesia)
- LRA5 stores sea cells as 0, so the training script sets them to missing before rescaling

**Targets (GlobFire).** Steps 1–2. Needs an Earth Engine account and a registered Google Cloud project (Community tier is free); put your own project ID in `PROJECT` in `globfire.ipynb`.
- The real column names are `IDate` and `FDate` (the catalog page says otherwise)
- Data runs from 2000 to October 2021; `IDate` is the day each patch burned, so weekly targets work

**Where things are saved.** The scripts use your `PERSISTENT_BUCKET` automatically: raw fire files in `<bucket>/globfire/`, prepared files in `<bucket>/pyrowatch/`.

**Using the prepared data without rebuilding it.** `weekly.zarr` and `targets_globfire_weekly.zarr` are in `gs://leap-persistent/agastyyak/pyrowatch/`. In `train_unet_loyo.py`, point only the two input paths at that folder and leave `ROOT` as your own bucket, so your results are written to your bucket, not Agastya's:
```python
INPUTS = "gs://leap-persistent/agastyyak/pyrowatch/weekly.zarr"
TARGETS = "gs://leap-persistent/agastyyak/pyrowatch/targets_globfire_weekly.zarr"
```

## Model
A small **U-Net** (2 down-sampling steps, grid padded to 12 × 20).
- One model for all lead times; lead time is an input
- Starts from **climatology** and learns a correction to it, so it begins as the baseline forecast
- Output: a fire probability per cell
- Inputs: 17 variables per week (14 weather variables, 2 ocean indices, recent fire) for 2 weeks, plus lead time, time of year, burnable-cell mask, climatology and latitude/longitude (39 channels in total)
- Loss: binary cross-entropy over cells that can burn (no extra weight on fire cases, so outputs stay calibrated probabilities)

## Hyperparameters and setup
| Setting | Value |
|---|---|
| Input history | 2 weeks |
| Base width | 16 (16 / 32 / 64 channels) |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-2 |
| Dropout | 0.2 |
| Batch size | 32 |
| Epochs | up to 50, early stopping (patience 10), best model kept |
| Hardware | one T4 GPU on LEAP; 21 folds run 7 at a time in about 5 minutes |

Overfitting was the main problem (validation loss rose from epoch 1). Shorter history, smaller width, higher weight decay and dropout reduced it. A lower learning rate (1e-4) was tried and dropped. Settings were chosen after comparing three configurations on 5-fold test scores, so results may be slightly optimistic.

To run training on a LEAP GPU server:
```bash
nohup sh -c 'seq 2001 2021 | xargs -P 7 -I{} sh -c "python train_unet_loyo.py --folds {} > loyo_{}.log 2>&1"' > /dev/null 2>&1 &
grep -A 40 "All test years" loyo_*.log
```

## Validation methodology
**Leave-one-year-out cross-validation, 2001–2021 (21 folds).**
- Test: one year held out
- Validation (early stopping): the next two years, wrapping round
- Training: the other 18 years
- Rescaling, climatology and the burnable-cell mask come from the training years only
- Training samples whose input weeks or target week touch a test or validation year are dropped

**Baselines**
- Climatology: historical fire frequency for each cell and week of the year (±2 weeks), from the training years
- Persistence: share of the last 4 weeks in which the cell burned

**Metric:** Brier skill score (BSS) = 1 − Brier(model) / Brier(climatology). The Brier score is the mean squared error of the probability. 20% means 20% less error than climatology; negative means worse. Scored on July–October, burnable cells.

## Results
All 21 test years pooled:

| Lead | U-Net BSS | Persistence BSS | Brier: U-Net | Brier: climatology |
|---|---|---|---|---|
| 2 weeks | **19.8%** | −6.4% | 0.0798 | 0.0995 |
| 3 weeks | **17.5%** | −21.2% | 0.0821 | 0.0995 |
| 4 weeks | **15.7%** | −31.9% | 0.0840 | 0.0995 |
| 5 weeks | **14.3%** | −40.2% | 0.0853 | 0.0995 |
| 6 weeks | **12.7%** | −47.0% | 0.0869 | 0.0995 |

- Beats climatology in 18 of 21 years at 2 weeks and 14 of 21 at 6 weeks
- Skill is in unusual years (average BSS at 2 → 6 weeks): quiet years +42% → +32%, big fire years +22% → +12%, ordinary years about 0%
- Worse than climatology in some years, most clearly 2001 and 2018
- Persistence is worse than climatology at every lead

**Limitations**
- It is not yet known how much skill comes from the El Niño and Dipole indices alone (needs a climatology + indices baseline)
- Probabilities have not been checked with a reliability diagram
- Each cell covers about 27,000 km², so forecasts show elevated risk over a large area, not at specific sites
- Neighbouring cells and weeks are correlated, so year-to-year spread is the better measure of uncertainty
- Peatland and orangutan/tiger habitat have not been scored separately yet
