import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
import fsspec

warnings.filterwarnings("ignore", message="Consolidated metadata")


SOURCE = os.environ.get("CHAOSBENCH", "gs://leap-persistent/cristiarsamosir/chaosbench")
OUT = os.environ.get("PYROWATCH_OUT",
                     os.environ.get("PERSISTENT_BUCKET", "gs://leap-persistent/agastyyak").rstrip("/")
                     + "/pyrowatch")
YEARS = range(2000, 2022)                 # 2000 = input history for 2001; GlobFire ends 2021
THREADS = 16                              # parallel reads; the T4 server has 8 CPUs, 16 threads is fine for I/O

LAT = slice(8.0, -7.5)                    # ChaosBench latitude runs north -> south
LON = slice(93.5, 120.5)

# (source folder, variable, pressure level or None) -> stored as e.g. "q850", "tp"
FEATURES = [("era5", v, lev) for v in ("q", "u", "v") for lev in (850, 700)]
FEATURES += [("lra5", v, None) for v in ("tp", "swvl1", "swvl2", "swvl3", "t2m", "d2m", "lai_hv", "lai_lv")]
SUM_VARS = {"tp"}                         # summed (not averaged) when going daily -> weekly

# SST boxes for the climate indices: (lat_north, lat_south, lon_west, lon_east), lon in 0-360
SST_BOXES = {
    "nino34_sst":   (5, -5, 190, 240),    # 5N-5S, 170W-120W
    "iod_west_sst": (10, -10, 50, 70),    # 10N-10S, 50-70E
    "iod_east_sst": (0, -10, 90, 110),    # 0-10S, 90-110E
}

fs, root = fsspec.core.url_to_fs(SOURCE)
root = root.rstrip("/")
out_fs, out_root = fsspec.core.url_to_fs(OUT)
SOURCES = sorted({s for s, _, _ in FEATURES} | {"oras5"})


def name_of(v, lev):
    return v if lev is None else f"{v}{lev}"


def list_days(src):
    """Map YYYYMMDD -> full URL of that day's zarr store."""
    out = {}
    for p in fs.ls(f"{root}/{src}", detail=False):
        m = re.search(r"(\d{8})\.zarr/?$", p)
        if m and int(m[1][:4]) in YEARS:
            out[m[1]] = fs.unstrip_protocol(p.rstrip("/"))
    return out


def coords(ds):
    la = "latitude" if "latitude" in ds.coords else "lat"
    lo = "longitude" if "longitude" in ds.coords else "lon"
    return la, lo


def box_mean(da, la, lo, box):
    n, s, w, e = box
    sub = da.sel({la: slice(n, s), lo: slice(w, e)})
    wts = np.cos(np.deg2rad(sub[la]))
    return float(sub.weighted(wts).mean().values)


def read_day(day):
    """One day -> (dict of 2-D box arrays, dict of SST index values)."""
    fields, idx = {}, {}
    for src in SOURCES:
        with xr.open_zarr(STORES[src][day], consolidated=None, chunks=None) as ds:
            la, lo = coords(ds)
            for s, v, lev in FEATURES:
                if s != src:
                    continue
                da = ds[v] if lev is None else ds[v].sel(level=lev)
                fields[name_of(v, lev)] = da.squeeze().sel({la: LAT, lo: LON}).values.astype("float32")
            if src == "oras5":
                sst = ds["sosstsst"].squeeze()
                for k, box in SST_BOXES.items():
                    idx[k] = box_mean(sst, la, lo, box)
            if "lat" not in GRID:
                sub = ds.sel({la: LAT, lo: LON})
                GRID["lat"], GRID["lon"] = sub[la].values, sub[lo].values
    return fields, idx


def exists(rel):
    return out_fs.exists(f"{out_root}/{rel}/.zmetadata") or out_fs.exists(f"{out_root}/{rel}/zarr.json")


def read_day_retry(day, tries=3):
    for attempt in range(1, tries + 1):
        try:
            return day, read_day(day)
        except Exception as e:
            if attempt == tries:
                return day, e
            time.sleep(5 * attempt)


print("Listing ChaosBench files ...", flush=True)
STORES = {s: list_days(s) for s in SOURCES}
GRID = {}
for s in SOURCES:
    print(f"  {s}: {len(STORES[s])} days found", flush=True)

failed = []
for year in YEARS:
    if exists(f"daily/{year}.zarr"):                       # saved by the earlier, per-year version
        print(f"{year}: already saved (whole year)", flush=True)
        continue
    for month in range(1, 13):
        tag = f"{year}-{month:02d}"
        if exists(f"daily/{tag}.zarr"):
            continue
        all_days = pd.date_range(f"{tag}-01", pd.Timestamp(f"{tag}-01") + pd.offsets.MonthEnd(0))
        days = [d for d in all_days.strftime("%Y%m%d") if all(d in STORES[s] for s in SOURCES)]
        if not days:
            print(f"{tag}: no data in the bucket, skipped", flush=True)
            continue
        t0 = time.time()
        with ThreadPoolExecutor(THREADS) as pool:
            results = list(pool.map(read_day_retry, days))
        bad = [(d, r) for d, r in results if isinstance(r, Exception)]
        good = [(d, r) for d, r in results if not isinstance(r, Exception)]
        for d, e in bad:
            failed.append(d)
            print(f"  WARNING {d} skipped after 3 tries: {str(e)[:100]}", flush=True)
        if not good:
            continue
        times = pd.to_datetime([d for d, _ in good])
        first = good[0][1]
        data = {k: (("time", "lat", "lon"), np.stack([r[0][k] for _, r in good])) for k in first[0]}
        data.update({k: (("time",), np.array([r[1][k] for _, r in good], "float32")) for k in first[1]})
        ds = xr.Dataset(data, coords={"time": times, "lat": GRID["lat"], "lon": GRID["lon"]})
        ds.to_zarr(f"{OUT}/daily/{tag}.zarr", mode="w")
        missing = len(all_days) - len(good)
        note = f", {missing} days missing" if missing else ""
        print(f"{tag}: {len(good)} days in {time.time() - t0:.0f}s{note}", flush=True)

if failed:
    print(f"\n{len(failed)} days failed and were skipped. Re-run later to retry them "
          f"(delete that month's store first): {failed[:20]}", flush=True)


print("\nBuilding weekly file ...", flush=True)
stores = []
for y in YEARS:
    if exists(f"daily/{y}.zarr"):
        stores.append(f"daily/{y}.zarr")
    else:
        stores += [f"daily/{y}-{m:02d}.zarr" for m in range(1, 13) if exists(f"daily/{y}-{m:02d}.zarr")]
parts = [xr.open_zarr(f"{OUT}/{p}") for p in stores]
daily = xr.concat(parts, dim="time").sortby("time").load()
sums = [v for v in daily.data_vars if v in SUM_VARS]
means = [v for v in daily.data_vars if v not in SUM_VARS]
weekly = xr.merge([
    daily[means].resample(time="W-MON", label="left", closed="left").mean(),
    daily[sums].resample(time="W-MON", label="left", closed="left").sum(min_count=1),
])
weekly["days_in_week"] = daily["time"].resample(time="W-MON", label="left", closed="left").count()
weekly.to_zarr(f"{OUT}/weekly.zarr", mode="w")
print(weekly)
print(f"\nSaved {OUT}/weekly.zarr  |  grid {weekly.sizes['lat']} x {weekly.sizes['lon']}, "
      f"{weekly.sizes['time']} weeks, {len(weekly.data_vars)} variables")
print("Note: check days_in_week; weeks at the start/end of the record may be partial.")
