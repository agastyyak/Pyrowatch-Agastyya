"""
globfire_to_weekly_grid.py: turn GlobFire daily burned patches into PyroWatch's
weekly 1.5 deg target grid, matching prep_chaosbench_weekly_leap.py exactly
(same 11 x 18 cells, same Monday-start weeks).

Run on LEAP after download_globfire.py has finished, from a notebook cell:
    !python globfire_to_weekly_grid.py
(or `python globfire_to_weekly_grid.py` in the Terminal). Years are processed in
parallel, one process per year; use `!python`, not `%run`, so the worker
processes start cleanly.

Input   <bucket>/globfire/daily_<year>.parquet   (from download_globfire.py)
Output  <bucket>/pyrowatch/targets_globfire_weekly.zarr with, per week and cell:
          burned_km2    burned area (km2), each patch split exactly between cells
          burned_frac   burned_km2 / cell area
          burned        1 if any burning that week, else 0  (the main target)
          new_fires     fires whose FIRST burn day is that week, placed in the
                        cell holding that day's patch (optional extra target)
        Weeks outside the GlobFire record are NaN (missing), not 0 (no fire):
        before 2000-11-01 (start of MODIS MCD64A1) and after the last burn day.
"""

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

warnings.filterwarnings("ignore", message="Consolidated metadata")
warnings.filterwarnings("ignore", message="invalid value encountered")

BUCKET = os.environ.get("PERSISTENT_BUCKET", "gs://leap-persistent/agastyyak").rstrip("/")
IN = os.environ.get("GLOBFIRE_IN", f"{BUCKET}/globfire")
OUT = os.environ.get("PYROWATCH_OUT", f"{BUCKET}/pyrowatch")
YEARS = range(2000, 2022)
WORKERS = min(8, os.cpu_count() or 1)
RECORD_START = pd.Timestamp("2000-11-01")          # MODIS MCD64A1 starts here

# Same cell centres as the ChaosBench cut-out (latitude north -> south)
LATS = np.round(np.arange(7.5, -7.5 - 1e-9, -1.5), 2)     # 11 rows
LONS = np.round(np.arange(94.5, 120.0 + 1e-9, 1.5), 2)    # 18 columns
HALF = 0.75
EQUAL_AREA = "EPSG:6933"


def read(name):
    with fsspec.open(f"{IN}/{name}.parquet", "rb") as f:
        return gpd.read_parquet(f)


def monday(ts):
    ts = pd.to_datetime(ts).dt.normalize()
    return ts - pd.to_timedelta(ts.dt.weekday, unit="D")


# ----------------------------------------------------------------------------
# Grid cells as polygons
# ----------------------------------------------------------------------------
LON_EDGE0, LAT_EDGE0 = LONS[0] - HALF, LATS[0] + HALF      # west edge, north edge


def make_cells():
    return gpd.GeoDataFrame(
        [{"iy": i, "ix": j, "geometry": box(lo - HALF, la - HALF, lo + HALF, la + HALF)}
         for i, la in enumerate(LATS) for j, lo in enumerate(LONS)], crs=4326)


def exists(path):
    fs, p = fsspec.core.url_to_fs(path)
    return fs.exists(p)


# ----------------------------------------------------------------------------
# 1. Worker: split one year's daily patches between the cells they touch
# ----------------------------------------------------------------------------
def process_year(year):
    warnings.filterwarnings("ignore", message="invalid value encountered")
    name = f"daily_{year}"
    if not exists(f"{IN}/{name}.parquet"):
        return year, None, None, None, f"{name}: not found, skipped"
    t0 = time.time()
    d = read(name)[["Id", "IDate", "geometry"]].copy()
    d = d.set_crs(4326, allow_override=True)
    d["geometry"] = d.geometry.make_valid()
    d = d[d.geometry.notna() & ~d.geometry.is_empty]
    d["day"] = pd.to_datetime(d["IDate"], unit="ms").dt.normalize()
    if d.empty:
        return year, None, None, None, f"{name}: empty"

    # Fast path: patches whose bounding box lies inside a single cell need no splitting
    b = d.geometry.bounds
    ix0 = np.floor((b["minx"] - LON_EDGE0) / 1.5).astype(int)
    ix1 = np.floor((b["maxx"] - LON_EDGE0) / 1.5).astype(int)
    iy0 = np.floor((LAT_EDGE0 - b["maxy"]) / 1.5).astype(int)
    iy1 = np.floor((LAT_EDGE0 - b["miny"]) / 1.5).astype(int)
    inside = (ix0 == ix1) & (iy0 == iy1) & ix0.between(0, len(LONS) - 1) & iy0.between(0, len(LATS) - 1)

    whole = d[inside].copy()
    whole["ix"], whole["iy"] = ix0[inside].values, iy0[inside].values
    whole["km2"] = whole.to_crs(EQUAL_AREA).area / 1e6

    # Slow path: patches crossing cell edges (or the grid edge) are cut exactly
    rest = d[~inside]
    if len(rest):
        cut = gpd.overlay(rest[["Id", "day", "geometry"]], make_cells(), how="intersection", keep_geom_type=False)
        cut = cut[cut.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
        cut["km2"] = cut.to_crs(EQUAL_AREA).area / 1e6
    else:
        cut = whole.iloc[:0]

    cols = ["Id", "day", "iy", "ix", "km2"]
    parts = pd.concat([pd.DataFrame(whole[cols]), pd.DataFrame(cut[cols])], ignore_index=True)
    f = parts.sort_values(["Id", "day", "km2"], ascending=[True, True, False]).drop_duplicates("Id")
    msg = (f"{name}: {len(d):,} patches ({int(inside.sum()):,} inside one cell, {len(rest):,} cut) -> "
           f"{parts['km2'].sum() / 1e4:,.2f} Mha in grid ({time.time() - t0:.0f}s)")
    return year, parts, f[["Id", "day", "iy", "ix"]], d["day"].max(), msg


def main():
    cells = make_cells()
    cell_km2 = cells.to_crs(EQUAL_AREA).area.values.reshape(len(LATS), len(LONS)) / 1e6

    print(f"Processing {len(YEARS)} years with {WORKERS} worker processes ...", flush=True)
    pieces, firsts, last_day = [], [], None
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(process_year, y) for y in YEARS]
        for fut in as_completed(futures):
            year, parts, first, lday, msg = fut.result()
            print(msg, flush=True)
            if parts is None:
                continue
            pieces.append(parts); firsts.append(first)
            last_day = lday if last_day is None else max(last_day, lday)

    pieces = pd.concat(pieces, ignore_index=True)
    firsts = pd.concat(firsts, ignore_index=True).sort_values("day").drop_duplicates("Id")  # fires crossing New Year
    print(f"\nLast burn day in the record: {last_day.date()}", flush=True)

    # ----------------------------------------------------------------------------
    # 2. Weekly grids
    # ----------------------------------------------------------------------------
    weeks = pd.date_range(monday(pd.Series([pd.Timestamp("2000-01-03")]))[0],
                          monday(pd.Series([last_day]))[0], freq="7D")
    w_index = {w: k for k, w in enumerate(weeks)}

    burned = np.zeros((len(weeks), len(LATS), len(LONS)), "float64")
    pieces["week"] = monday(pieces["day"])
    agg = pieces.groupby(["week", "iy", "ix"])["km2"].sum().reset_index()
    burned[agg["week"].map(w_index), agg["iy"], agg["ix"]] = agg["km2"]

    new = np.zeros_like(burned)
    firsts["week"] = monday(firsts["day"])
    agg = firsts.groupby(["week", "iy", "ix"]).size().reset_index(name="n")
    new[agg["week"].map(w_index), agg["iy"], agg["ix"]] = agg["n"]

    # weeks outside the record are missing, not "no fire"
    valid = (weeks >= monday(pd.Series([RECORD_START]))[0] + pd.Timedelta(days=7)) & \
            (weeks + pd.Timedelta(days=6) <= last_day)
    burned[~valid] = np.nan
    new[~valid] = np.nan

    ds = xr.Dataset(
        {
            "burned_km2": (("time", "lat", "lon"), burned.astype("float32")),
            "burned_frac": (("time", "lat", "lon"), (burned / cell_km2).astype("float32")),
            "burned": (("time", "lat", "lon"), np.where(np.isnan(burned), np.nan, burned > 0).astype("float32")),
            "new_fires": (("time", "lat", "lon"), new.astype("float32")),
            "cell_km2": (("lat", "lon"), cell_km2.astype("float32")),
        },
        coords={"time": weeks, "lat": LATS.astype("float32"), "lon": LONS.astype("float32")},
        attrs={"source": "GlobFire v2 daily perimeters (JRC/GWIS), Earth Engine",
               "weeks": "Monday-start, labelled by the Monday",
               "last_burn_day": str(last_day.date())},
    )
    ds.to_zarr(f"{OUT}/targets_globfire_weekly.zarr", mode="w")

    # ----------------------------------------------------------------------------
    # 3. Checks
    # ----------------------------------------------------------------------------
    print(ds)
    yearly = ds["burned_km2"].sum(("lat", "lon")).groupby("time.year").sum() / 1e4
    print("\nBurned area in the grid per year (Mha):")
    print(yearly.to_series().round(2).to_string())
    pos = float(ds["burned"].where(np.isfinite(ds["burned"])).mean())
    print(f"\nShare of cell-weeks with any burning: {pos:.1%}")
    print(f"Valid weeks: {int(valid.sum())} of {len(weeks)} "
          f"({weeks[valid][0].date()} to {weeks[valid][-1].date()})")
    print(f"Saved {OUT}/targets_globfire_weekly.zarr")


if __name__ == "__main__":
    main()
