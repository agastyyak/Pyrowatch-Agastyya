import argparse

import os
import time

import fsspec
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr


BUCKET = os.environ.get("PERSISTENT_BUCKET", "gs://leap-persistent/agastyyak").rstrip("/")
ROOT = f"{BUCKET}/pyrowatch"
INPUTS = f"{ROOT}/weekly.zarr"
TARGETS = f"{ROOT}/targets_globfire_weekly.zarr"

THRESHOLD_KM2 = 1.0
HISTORY = 2                                    # input weeks
LEADS = [2, 3, 4, 5, 6]
SEASON = [7, 8, 9, 10]                         # July-October
ALL_YEARS = list(range(2001, 2022))
FOLDS = {yr: [yr] for yr in ALL_YEARS}                                           # one fold per year


def val_years_for(k):
    i = ALL_YEARS.index(k)
    return [ALL_YEARS[(i + 1) % len(ALL_YEARS)], ALL_YEARS[(i + 2) % len(ALL_YEARS)]]

FIELD_VARS = ["q850", "q700", "u850", "u700", "v850", "v700",
              "tp", "swvl1", "swvl2", "swvl3", "t2m", "d2m", "lai_hv", "lai_lv"]
LAND_VARS = ["tp", "swvl1", "swvl2", "swvl3", "t2m", "d2m", "lai_hv", "lai_lv"]

EPOCHS, PATIENCE, BATCH = 50, 10, 32
LR = 1e-3                                      # learning rate
WEIGHT_DECAY = 1e-2                            # penalty on large weights (regularisation)
BASE = 16                                      # U-Net width: 16 / 32 / 64 channels at the 3 levels
DROPOUT = 0.2                                  # share of features randomly switched off in training
OUT = f"{ROOT}/unet_loyo_h{HISTORY}_b{BASE}_lr{LR:g}_wd{WEIGHT_DECAY:g}_do{DROPOUT:g}"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="*", type=int, default=ALL_YEARS)
ap.add_argument("--combine", action="store_true", help="only combine saved fold results")
ARGS = ap.parse_args()
if len(ARGS.folds) == 1:
    torch.set_num_threads(2)

t0 = time.time()
x = xr.open_zarr(INPUTS).load()
y = xr.open_zarr(TARGETS).load()
times = np.intersect1d(x.time.values, y.time.values)
x, y = x.sel(time=times), y.sel(time=times)
times = pd.DatetimeIndex(times)
year = times.year.values
woy = np.minimum(times.isocalendar().week.values.astype(int), 52) - 1           # 0..51

km2 = y["burned_km2"].values
target = (km2 > THRESHOLD_KM2).astype("float32")
target[np.isnan(km2)] = np.nan
T, H, W = target.shape
fire = np.nan_to_num(target)                                                    # past fire as an input

fields_raw = np.stack([x[v].values for v in FIELD_VARS], 1).astype("float32")   # T, 14, H, W
land = (np.nan_to_num(x["t2m"].values) > 0).any(0)                             # LRA5 stores sea as 0
for v in LAND_VARS:
    fields_raw[:, FIELD_VARS.index(v), ~land] = np.nan
idx_raw = np.stack([x["nino34_sst"].values, (x["iod_west_sst"] - x["iod_east_sst"]).values], 1)

print(f"Settings: history {HISTORY} wk, base {BASE}, lr {LR:g}, weight decay {WEIGHT_DECAY:g}, "
      f"dropout {DROPOUT:g} -> {OUT}", flush=True)
print(f"Loaded {T} weeks ({times[0].date()} to {times[-1].date()}), grid {H}x{W}, "
      f"land cells {int(land.sum())}, device {DEVICE} ({time.time() - t0:.0f}s)", flush=True)


def prepare(train_years):
    """Inputs normalised, climatology and burnable mask, from training years only."""
    tw = np.isin(year, train_years)
    mu = np.nanmean(fields_raw[tw], axis=(0, 2, 3), keepdims=True)
    sd = np.nanstd(fields_raw[tw], axis=(0, 2, 3), keepdims=True) + 1e-6
    fields = np.nan_to_num((fields_raw - mu) / sd)

    idx_clim = np.stack([np.nanmean(idx_raw[tw & (woy == w)], 0) for w in range(52)])
    idx = idx_raw - idx_clim[woy]
    idx = (idx / (np.nanstd(idx[tw], 0) + 1e-6)).astype("float32")

    weekly = np.concatenate([fields, np.broadcast_to(idx[:, :, None, None], (T, 2, H, W)),
                             fire[:, None]], 1).astype("float32")                # T, 17, H, W
    clim = np.zeros((52, H, W), "float32")
    for w in range(52):
        near = [(w + k) % 52 for k in range(-2, 3)]                             # +/- 2 weeks
        clim[w] = np.nanmean(target[tw & np.isin(woy, near)], 0)
    clim = np.clip(np.nan_to_num(clim), 1e-3, 1 - 1e-3)
    burnable = (np.nansum(target[tw], 0) > 0).astype("float32")
    return dict(weekly=weekly, clim=clim, burnable=burnable,
                rate=float(np.nanmean(target[tw][:, burnable > 0])))


def split(test_years, val_years, train_years):
    """Test: target week in a test year (inputs may come from any year: no leakage).
    Val: target in a val year, inputs not in a test year.
    Train: target in a training year AND every input week in a training year (or 2000)."""
    allowed = set(train_years) | {2000}
    out = {"train": [], "val": [], "test": []}
    for t in range(HISTORY - 1, T):
        for L in LEADS:
            if t + L >= T or np.isnan(target[t + L]).all():
                continue
            ty = year[t + L]
            window = set(year[t - HISTORY + 1: t + L + 1])
            if ty in test_years:
                out["test"].append((t, L))
            elif ty in val_years and not window & set(test_years):
                out["val"].append((t, L))
            elif ty in train_years and window <= allowed:
                out["train"].append((t, L))
    return {k: np.array(v) for k, v in out.items()}


def make_batch(P, s):
    t, L = s[:, 0], s[:, 1]
    hist = t[:, None] + np.arange(-HISTORY + 1, 1)[None]
    xb = P["weekly"][hist].reshape(len(s), -1, H, W)                            # B, HISTORY*17, H, W
    w = woy[t + L]
    c = P["clim"][w]
    n = len(s)
    static = np.stack([np.broadcast_to((L / 6)[:, None, None], (n, H, W)),
                       np.broadcast_to(np.sin(2 * np.pi * w / 52)[:, None, None], (n, H, W)),
                       np.broadcast_to(np.cos(2 * np.pi * w / 52)[:, None, None], (n, H, W)),
                       np.broadcast_to(P["burnable"], (n, H, W)),
                       np.log(c / (1 - c))], 1)
    xb = np.concatenate([xb, static], 1).astype("float32")
    pad = ((0, 0), (0, 0), (0, 12 - H), (0, 20 - W))                            # 11x18 -> 12x20
    return (torch.from_numpy(np.pad(xb, pad)), torch.from_numpy(np.pad(c, pad[1:])),
            torch.from_numpy(np.pad(target[t + L], pad[1:])))


# ----------------------------------------------------------------------------
# Model: small U-Net (2 down-sampling steps), predicts a correction to climatology
# ----------------------------------------------------------------------------
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Dropout2d(DROPOUT),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, base=BASE):
        super().__init__()
        self.e0, self.e1, self.e2 = block(cin, base), block(base, base * 2), block(base * 2, base * 4)
        self.d1, self.d0 = block(base * 4 + base * 2, base * 2), block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)          # starts at climatology

    def forward(self, x):
        clim_logit = x[:, -1:]
        a = self.e0(x)
        b = self.e1(F.max_pool2d(a, 2))
        c = self.e2(F.max_pool2d(b, 2))
        u = self.d1(torch.cat([F.interpolate(c, size=b.shape[-2:]), b], 1))
        u = self.d0(torch.cat([F.interpolate(u, size=a.shape[-2:]), a], 1))
        return (clim_logit + self.out(u))[:, 0]


IN_CH = HISTORY * 17 + 5


# ----------------------------------------------------------------------------
# One fold
# ----------------------------------------------------------------------------
def run_fold(k):
    test_years = FOLDS[k]
    val_years = val_years_for(k)
    train_years = [yy for yy in ALL_YEARS if yy not in test_years and yy not in val_years]
    P = prepare(train_years)
    S = split(test_years, val_years, train_years)
    print(f"\nTest year {k}: test {test_years} | val {val_years} | samples train {len(S['train'])}, "
          f"val {len(S['val'])}, test {len(S['test'])} | fire rate {P['rate']:.1%}", flush=True)

    torch.manual_seed(k); np.random.seed(k)
    model = UNet(IN_CH).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    mask = torch.from_numpy(np.pad(P["burnable"], ((0, 12 - H), (0, 20 - W)))).to(DEVICE)

    def loss_fn(logits, yb):
        valid = mask[None] * torch.isfinite(yb)
        l = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(yb), reduction="none")
        return (l * valid).sum() / valid.sum().clamp(min=1)

    def run(s, train):
        model.train(train); total = n = 0
        order = np.random.permutation(len(s)) if train else np.arange(len(s))
        with torch.set_grad_enabled(train):
            for i in range(0, len(s), BATCH):
                xb, _, yb = make_batch(P, s[order[i:i + BATCH]])
                loss = loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE))
                if train:
                    opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(xb); n += len(xb)
        return total / n

    best, wait, history, t1 = float("inf"), 0, [], time.time()
    for ep in range(EPOCHS):
        tr, va = run(S["train"], True), run(S["val"], False)
        history.append((k, ep + 1, tr, va))
        if va < best - 1e-5:
            best, wait = va, 0
            best_state = {n_: v.detach().cpu().clone() for n_, v in model.state_dict().items()}
        else:
            wait += 1
        if ep == 0 or (ep + 1) % 5 == 0 or wait >= PATIENCE:
            print(f"  epoch {ep + 1:3d}  train {tr:.4f}  val {va:.4f}  ({time.time() - t1:.0f}s)", flush=True)
        if wait >= PATIENCE:
            print("  early stopping", flush=True)
            break
    model.load_state_dict(best_state)

    model.eval(); Pr, C, Y = [], [], []
    with torch.no_grad():
        for i in range(0, len(S["test"]), 64):
            xb, cb, yb = make_batch(P, S["test"][i:i + 64])
            Pr.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy()[:, :H, :W])
            C.append(cb.numpy()[:, :H, :W]); Y.append(yb.numpy()[:, :H, :W])
    st = S["test"]
    res = dict(prob=np.concatenate(Pr), clim=np.concatenate(C), y=np.concatenate(Y),
               persist=np.stack([fire[max(t - 3, 0):t + 1].mean(0) for t in st[:, 0]]),    # last 4 weeks
               issue=st[:, 0], lead=st[:, 1], target_time=times[st[:, 0] + st[:, 1]].values,
               burnable=P["burnable"])
    print(f"  fold {k} done in {time.time() - t1:.0f}s", flush=True)
    return model, res, history


def values(res, L, season_only=True):
    """Flatten predictions for one lead over burnable cells (and July-October)."""
    m = res["lead"] == L
    if season_only:
        m &= np.isin(pd.DatetimeIndex(res["target_time"]).month, SEASON)
    cell = (res["burnable"] > 0)[None] & np.isfinite(res["y"][m])
    return {k: res[k][m][cell] for k in ["prob", "clim", "persist", "y"]}


def scores(v):
    b = {k: float(np.mean((v[k] - v["y"]) ** 2)) for k in ["prob", "clim", "persist"]}
    return {"n": len(v["y"]), "fire_rate": float(v["y"].mean()),
            "brier_unet": b["prob"], "brier_climatology": b["clim"], "brier_persistence": b["persist"],
            "BSS_unet": 1 - b["prob"] / b["clim"], "BSS_persistence": 1 - b["persist"] / b["clim"]}


# run folds
fs, root = fsspec.core.url_to_fs(OUT); fs.makedirs(root, exist_ok=True)
fold_file = lambda k: f"{OUT}/test_predictions_fold{k}.npz"
saved = lambda k: fs.exists(fold_file(k).split("://", 1)[-1])

if not ARGS.combine:
    for k in ARGS.folds:
        model, res, hist = run_fold(k)
        with fsspec.open(f"{OUT}/model_fold{k}.pt", "wb") as f:
            torch.save(model.state_dict(), f)
        with fsspec.open(fold_file(k), "wb") as f:
            np.savez_compressed(f, **res)
        with fsspec.open(f"{OUT}/loss_fold{k}.csv", "w") as f:
            pd.DataFrame(hist, columns=["fold", "epoch", "train", "val"]).to_csv(f, index=False)
        bss = [scores(values(res, L))["BSS_unet"] for L in LEADS]
        print(f"  fold {k} Jul-Oct BSS by lead: " +
              ", ".join(f"{L}w {b:+.3f}" for L, b in zip(LEADS, bss)), flush=True)

missing = [k for k in FOLDS if not saved(k)]
if missing:
    print(f"\nFolds still missing: {missing}. The last fold to finish will combine all results.", flush=True)
    raise SystemExit

all_res = {}
for k in FOLDS:
    with fsspec.open(fold_file(k), "rb") as f:
        all_res[k] = dict(np.load(f, allow_pickle=True))

fold_rows = [{"fold": k, "test_years": " ".join(map(str, FOLDS[k])), "lead_weeks": L,
              **scores(values(all_res[k], L))} for k in FOLDS for L in LEADS]
lead_rows = []
for L in LEADS:
    v = [values(all_res[k], L) for k in FOLDS]
    pooled = {key: np.concatenate([vv[key] for vv in v]) for key in v[0]}
    lead_rows.append({"lead_weeks": L, **scores(pooled)})
by_lead, by_fold = pd.DataFrame(lead_rows), pd.DataFrame(fold_rows)

print("\n=== All test years 2001-2021, July-October, burnable cells "
      "(BSS > 0 = better than climatology) ===\n" + by_lead.round(4).to_string(index=False), flush=True)
print("\n=== BSS of the U-Net per test year (rows) and lead (columns), July-October ===\n" +
      by_fold.pivot(index="test_years", columns="lead_weeks", values="BSS_unet").round(3).to_string(),
      flush=True)
yr_rate = by_fold.groupby("test_years")["fire_rate"].first()
print("\n=== Fire rate per test year (July-October, > 1 km2) ===\n" + yr_rate.round(3).to_string(), flush=True)
with fsspec.open(f"{OUT}/results_by_lead.csv", "w") as f:
    by_lead.to_csv(f, index=False)
with fsspec.open(f"{OUT}/results_by_fold.csv", "w") as f:
    by_fold.to_csv(f, index=False)
print(f"\nSaved combined results to {OUT}  (this process: {time.time() - t0:.0f}s)", flush=True)
