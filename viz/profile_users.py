"""
profile_users.py
----------------
Compute mobility signatures for the 2000-user sample and find the most
interesting individuals to use as case studies in the Prism Blog figures.

Metrics per user
----------------
- home_row, home_col        : estimated home cell
- median_radius             : typical daily reach (Chebyshev from home)
- max_radius                : maximum single-step reach
- night_radius              : median radius during night phases (t 0-11)
- day_radius                : median radius during day phases (t 18-35, 9am-5:30pm)
- regularity                : autocorrelation of daily radii → how repetitive
- n_distinct_cells          : number of unique cells visited
- commute_distance          : median distance during peak commute (t 14-19, 7-9:30am)
- evening_commute           : median distance during evening commute (t 34-39, 5-7pm)
- night_mobility_ratio      : fraction of records during night hours
- peak_phase                : phase with highest median radius
- radius_cv                 : coefficient of variation across phases (routine vs erratic)

Run:
    python viz/profile_users.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import polars as pl
import duckdb
from pathlib import Path

DATA_DIR   = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/data/yjmob100k")
PARQUET    = DATA_DIR / "trajectory_sample.parquet"
UIDS_FILE  = DATA_DIR / "sample_uids.npy"
GRID       = 201
N_PHASES   = 48

conn = duckdb.connect(":memory:")
conn.execute("SET memory_limit='6GB'")

print("Loading sample UIDs...")
uids = np.load(UIDS_FILE)
print(f"  {len(uids)} users in sample")

# ── Per-user profiling ─────────────────────────────────────────────────────────

def detect_home(df: pl.DataFrame):
    night = df.filter(pl.col("t") <= 11)
    if len(night) == 0:
        night = df
    top = night.group_by(["y","x"]).agg(pl.len().alias("n")).sort("n", descending=True).row(0)
    return top[0], top[1]  # y, x

def chebyshev(ys, xs, hy, hx):
    return np.maximum(np.abs(ys - hy), np.abs(xs - hx)).astype(float)

def temporal_radii(df: pl.DataFrame, hy: int, hx: int) -> np.ndarray:
    """Median radius for each of 48 phases."""
    radii = np.zeros(N_PHASES)
    for t in range(N_PHASES):
        sub = df.filter(pl.col("t") == t)
        if len(sub) == 0:
            continue
        d = chebyshev(sub["y"].to_numpy(), sub["x"].to_numpy(), hy, hx)
        radii[t] = np.median(d)
    return radii

def regularity_score(df: pl.DataFrame, hy: int, hx: int) -> float:
    """
    Day-to-day regularity: correlation between consecutive days' radius profiles.
    High = routine worker; low = erratic schedule.
    """
    days = sorted(df["d"].unique().to_list())
    profiles = []
    for day in days:
        sub = df.filter(pl.col("d") == day)
        r = np.zeros(N_PHASES)
        for t in range(N_PHASES):
            s = sub.filter(pl.col("t") == t)
            if len(s) > 0:
                r[t] = np.median(chebyshev(s["y"].to_numpy(), s["x"].to_numpy(), hy, hx))
        profiles.append(r)
    if len(profiles) < 2:
        return 0.0
    corrs = []
    for i in range(len(profiles) - 1):
        c = np.corrcoef(profiles[i], profiles[i+1])[0,1]
        if not np.isnan(c):
            corrs.append(c)
    return float(np.mean(corrs)) if corrs else 0.0

print("\nProfiling users (this takes ~2-3 min for 2000 users)...")

rows = []
batch_size = 200

for batch_start in range(0, len(uids), batch_size):
    batch = uids[batch_start : batch_start + batch_size].tolist()
    uid_list = ", ".join(str(u) for u in batch)
    arrow = conn.execute(f"""
        SELECT uid, d, t, x, y
        FROM read_parquet('{PARQUET}')
        WHERE uid IN ({uid_list})
        ORDER BY uid, d, t
    """).arrow()
    batch_df = pl.from_arrow(arrow)

    for uid in batch:
        df = batch_df.filter(pl.col("uid") == uid).drop("uid")
        if len(df) < 50:
            continue

        hy, hx = detect_home(df)
        radii   = temporal_radii(df, hy, hx)
        all_d   = chebyshev(df["y"].to_numpy(), df["x"].to_numpy(), hy, hx)

        night_mask = df["t"].to_numpy() <= 11
        day_mask   = (df["t"].to_numpy() >= 18) & (df["t"].to_numpy() <= 35)
        morn_mask  = (df["t"].to_numpy() >= 14) & (df["t"].to_numpy() <= 19)
        eve_mask   = (df["t"].to_numpy() >= 34) & (df["t"].to_numpy() <= 39)

        night_r  = float(np.median(all_d[night_mask])) if night_mask.any() else 0.0
        day_r    = float(np.median(all_d[day_mask]))   if day_mask.any()  else 0.0
        morn_r   = float(np.median(all_d[morn_mask]))  if morn_mask.any() else 0.0
        eve_r    = float(np.median(all_d[eve_mask]))   if eve_mask.any()  else 0.0

        reg = regularity_score(df, hy, hx)

        rows.append({
            "uid":                  int(uid),
            "home_y":               hy,
            "home_x":               hx,
            "median_radius":        float(np.median(all_d)),
            "max_radius":           float(np.max(all_d)),
            "night_radius":         night_r,
            "day_radius":           day_r,
            "morning_commute_r":    morn_r,
            "evening_commute_r":    eve_r,
            "n_records":            len(df),
            "n_distinct_cells":     int(df.select(["x","y"]).unique().height),
            "regularity":           reg,
            "radius_cv":            float(np.std(radii) / (np.mean(radii) + 1e-6)),
            "peak_phase":           int(np.argmax(radii)),
            "commute_asymmetry":    abs(morn_r - eve_r) / (morn_r + eve_r + 1e-6),
            "day_night_ratio":      day_r / (night_r + 1e-6),
        })

    done = min(batch_start + batch_size, len(uids))
    print(f"  {done}/{len(uids)} users profiled", end="\r")

print(f"\nDone. {len(rows)} users profiled.")

profiles = pl.DataFrame(rows)
out_path = DATA_DIR / "user_profiles.parquet"
profiles.write_parquet(str(out_path))
print(f"Saved → {out_path}")

# ── Find interesting archetypes ───────────────────────────────────────────────

print("\n" + "="*60)
print("ARCHETYPES")
print("="*60)

def show(label, df_sub, n=5):
    print(f"\n── {label} (top {n}) ──")
    for row in df_sub.head(n).iter_rows(named=True):
        print(f"  uid={row['uid']:6d}  home=({row['home_y']},{row['home_x']})  "
              f"median_r={row['median_radius']:.1f}  max_r={row['max_radius']:.0f}  "
              f"regularity={row['regularity']:.2f}  cells={row['n_distinct_cells']}  "
              f"day/night={row['day_night_ratio']:.1f}  cv={row['radius_cv']:.2f}")

# 1. Strong 9-5 commuter: high regularity, high day/night ratio, moderate radius
commuter = (profiles
    .filter(pl.col("regularity") > 0.5)
    .filter(pl.col("day_night_ratio") > 3)
    .filter(pl.col("median_radius").is_between(5, 40))
    .sort("regularity", descending=True))
show("STRONG COMMUTER (high regularity + high day/night ratio)", commuter)

# 2. Hyper-local: very small radius, low mobility
hyperlocal = (profiles
    .filter(pl.col("median_radius") < 5)
    .filter(pl.col("max_radius") < 20)
    .sort("median_radius"))
show("HYPER-LOCAL (tiny range)", hyperlocal)

# 3. High explorer: large radius, many distinct cells
explorer = (profiles
    .filter(pl.col("median_radius") > 20)
    .filter(pl.col("n_distinct_cells") > 200)
    .sort("n_distinct_cells", descending=True))
show("EXPLORER (large range, many cells)", explorer)

# 4. Night owl / shift worker: high night radius, low morning commute
night_worker = (profiles
    .filter(pl.col("night_radius") > 5)
    .filter(pl.col("day_night_ratio") < 1.5)
    .sort("night_radius", descending=True))
show("NIGHT WORKER (active at night)", night_worker)

# 5. Erratic / irregular: low regularity, high cv
erratic = (profiles
    .filter(pl.col("regularity") < 0.2)
    .filter(pl.col("radius_cv") > 1.0)
    .sort("radius_cv", descending=True))
show("ERRATIC / IRREGULAR schedule", erratic)

# Summary stats
print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)
print(profiles.describe())
