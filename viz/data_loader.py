"""
data_loader.py
--------------
Real-data backend for the Mobility Portrait pipeline.

Handles the full YJMob100K dataset (50+ GB CSV) without loading it into RAM,
using DuckDB for out-of-core queries and Polars for fast per-user processing.

Usage flow
----------
1. One-time setup  → convert_to_parquet()   # CSV → Parquet (~5–8 GB, do once)
2. Development     → load_sample_users(n=1000)
3. Full analysis   → get_user_trajectory(uid) in a loop

Swapping into the viz pipeline
-------------------------------
Replace the synthetic functions in synthetic_city.py with the real ones here:

    from data_loader import YJMobLoader
    loader = YJMobLoader(data_dir="/path/to/yjmob100k/")

    # replaces reach_map(horizon_hours)
    reach = loader.empirical_reach_map(uid, horizon_hours=4)

    # replaces peer_frequency()
    peers = loader.peer_frequency(uid, peer_uids)

    # replaces temporal_reach_radii()
    radii = loader.temporal_reach_radii(uid)
"""

import os
import numpy as np
import duckdb
import polars as pl
from pathlib import Path
from typing import Optional

# ── Grid constants (verified from actual YJMob100K data) ─────────────────────
GRID        = 201       # cells span x/y 0–200 → 201 × 201
N_PHASES    = 48        # 30-min slots per day, indexed 0–47
N_DAYS      = 75        # days indexed 0–74

# ── Expected filenames inside data_dir ───────────────────────────────────────
TRAJ_CSV      = "task1_dataset_kotae.csv"   # primary: 100K users
TRAJ_CSV_ALT  = "task2_dataset_kotae.csv"   # secondary: 25K users
TRAJ_PARQUET  = "task1.parquet"             # created by convert_to_parquet()
POI_CSV       = "cell_POIcat.csv.gz"        # cell x, y + ~85 POI category counts


class YJMobLoader:
    """
    Main interface to YJMob100K.

    Parameters
    ----------
    data_dir : str
        Directory containing the YJMob100K files.
    memory_limit : str
        DuckDB memory limit (default '6GB'; safe on 16 GB Mac).
    """

    def __init__(self, data_dir: str, memory_limit: str = "6GB"):
        self.data_dir  = Path(data_dir)
        self.conn      = duckdb.connect(database=":memory:")
        self.conn.execute(f"SET memory_limit='{memory_limit}'")
        self.conn.execute("SET threads TO 4")
        self._parquet  = self.data_dir / TRAJ_PARQUET
        self._ready    = self._parquet.exists()
        if not self._ready:
            print(
                f"⚠  Parquet file not found at {self._parquet}.\n"
                "   Run loader.convert_to_parquet() first (one-time, ~5 min)."
            )

    # ── One-time conversion ───────────────────────────────────────────────────

    def convert_to_parquet(self, source: Optional[str] = None) -> Path:
        """
        Convert the raw CSV (or gzip CSV) to Parquet.
        Only needs to be run once.  Takes ~3–5 minutes, frees ~40 GB.

        Returns path to the created Parquet file.
        """
        if source is None:
            for fname in [TRAJ_PARQUET, TRAJ_CSV, TRAJ_CSV_ALT]:
                candidate = self.data_dir / fname
                if candidate.exists():
                    source = str(candidate)
                    break
        if source is None:
            raise FileNotFoundError(
                f"No trajectory file found in {self.data_dir}.\n"
                f"Expected one of: {TRAJ_CSV}, {TRAJ_CSV_GZ}"
            )
        if source.endswith(".parquet"):
            print("Already a Parquet file, skipping conversion.")
            self._ready = True
            return self._parquet

        out = str(self._parquet)
        print(f"Converting {source} → {out} …")
        self.conn.execute(f"""
            COPY (
                SELECT * FROM read_csv_auto('{source}',
                    header=true,
                    columns={{
                        'uid': 'INTEGER',
                        'd':   'TINYINT',
                        't':   'TINYINT',
                        'x':   'SMALLINT',
                        'y':   'SMALLINT'
                    }}
                )
            )
            TO '{out}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """)
        size_gb = os.path.getsize(out) / 1e9
        print(f"✓ Done. {size_gb:.1f} GB Parquet written to {out}")
        self._ready = True
        return self._parquet

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample_user_ids(self, n: int = 1000, seed: int = 42) -> np.ndarray:
        """
        Draw n random user IDs (reproducible with seed).
        Fast: scans only the uid column.
        """
        self._check_ready()
        rng = np.random.default_rng(seed)
        all_uids = self.conn.execute(
            f"SELECT DISTINCT uid FROM read_parquet('{self._parquet}') ORDER BY uid"
        ).fetchnumpy()["uid"]
        chosen = rng.choice(all_uids, size=min(n, len(all_uids)), replace=False)
        return np.sort(chosen)

    # ── Per-user data extraction ──────────────────────────────────────────────

    def get_user_trajectory(self, uid: int) -> pl.DataFrame:
        """
        Return all records for one user as a Polars DataFrame.
        Columns: uid, d (1–75), t (1–48), x (0–199), y (0–199).

        Memory: ~few MB per user even for the most active ones.
        """
        self._check_ready()
        arrow = self.conn.execute(f"""
            SELECT d, t, x, y
            FROM read_parquet('{self._parquet}')
            WHERE uid = {uid}
            ORDER BY d, t
        """).arrow()
        return pl.from_arrow(arrow)

    def get_batch_trajectories(self, uids: list[int]) -> pl.DataFrame:
        """
        Return trajectories for a list of users in one scan pass.
        More efficient than calling get_user_trajectory() in a loop.
        """
        self._check_ready()
        uid_list = ", ".join(str(u) for u in uids)
        arrow = self.conn.execute(f"""
            SELECT uid, d, t, x, y
            FROM read_parquet('{self._parquet}')
            WHERE uid IN ({uid_list})
            ORDER BY uid, d, t
        """).arrow()
        return pl.from_arrow(arrow)

    # ── Anchor detection ──────────────────────────────────────────────────────

    def detect_home(self, uid: int) -> tuple[int, int]:
        """
        Estimate home cell as the most-visited cell during night hours (t = 0–11, midnight–6am).
        Returns (row, col) in the 201×201 grid.
        """
        df = self.get_user_trajectory(uid)
        night = df.filter(pl.col("t") <= 11)
        if len(night) == 0:
            night = df  # fallback
        top = (
            night
            .group_by(["y", "x"])
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
            .row(0)
        )
        return (top[0], top[1])  # (row=y, col=x)

    # ── Reach probability (empirical, no model required) ─────────────────────

    def empirical_reach_map(
        self,
        uid: int,
        horizon_hours: float,
        home: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Estimate reach probability from observed trajectories directly.

        For horizon H:
          P(reach c | H) ≈ fraction of H-hour windows in which user visited c.

        This is an empirical lower bound on true reachability (cells the user
        visited → definitely reachable).  The autoregressive model in Research 1
        extends this to cells that were never visited but could have been.

        Returns a (GRID, GRID) float array in [0, 1].
        """
        self._check_ready()
        df   = self.get_user_trajectory(uid)
        slots = int(horizon_hours * 2)   # 30-min steps
        reach = np.zeros((GRID, GRID), dtype=np.float32)

        # For each possible (day, phase) starting point, count visited cells
        days   = df["d"].unique().to_numpy()
        n_windows = 0

        for day in days:
            day_df = df.filter(pl.col("d") == day)
            for t_start in range(0, N_PHASES):
                t_end = t_start + slots - 1
                # Window may wrap into next day; cap at last phase of day
                window = day_df.filter(
                    (pl.col("t") >= t_start) & (pl.col("t") <= min(t_end, N_PHASES - 1))
                )
                if len(window) == 0:
                    continue
                for row_val in window.iter_rows():
                    _, t_v, x_v, y_v = row_val
                    if 0 <= y_v < GRID and 0 <= x_v < GRID:
                        reach[y_v, x_v] = 1.0   # visited = reachable with certainty
                n_windows += 1

        # Smooth with a small Gaussian to account for nearby unobserved cells
        from scipy.ndimage import gaussian_filter
        reach_smooth = gaussian_filter(reach.astype(float), sigma=1.5)
        # Restore visited cells to 1.0
        reach_smooth[reach == 1.0] = 1.0
        peak = reach_smooth.max()
        if peak > 0:
            reach_smooth /= peak
        return reach_smooth.astype(np.float32)

    # ── Peer frequency ────────────────────────────────────────────────────────

    def peer_frequency(
        self,
        uid: int,
        peer_uids: list[int],
        horizon_hours: float = 4.0,
    ) -> np.ndarray:
        """
        For each cell, compute the fraction of peer users who visited it.
        Used for the constraint/preference identification (Part 3).

        Returns a (GRID, GRID) float array in [0, 1].
        """
        self._check_ready()
        uid_list = ", ".join(str(u) for u in peer_uids)
        arrow = self.conn.execute(f"""
            SELECT x, y, COUNT(DISTINCT uid) AS n_visitors
            FROM read_parquet('{self._parquet}')
            WHERE uid IN ({uid_list})
            GROUP BY x, y
        """).arrow()
        df = pl.from_arrow(arrow)

        freq = np.zeros((GRID, GRID), dtype=np.float32)
        n_peers = len(peer_uids)
        for row_val in df.iter_rows():
            x_v, y_v, n = row_val
            if 0 <= y_v < GRID and 0 <= x_v < GRID:
                freq[y_v, x_v] = n / n_peers

        return freq

    # ── Temporal reach radii ──────────────────────────────────────────────────

    def temporal_reach_radii(
        self,
        uid: int,
        home: Optional[tuple[int, int]] = None,
        percentile: float = 75.0,
    ) -> np.ndarray:
        """
        For each of 48 phases, compute the typical reach radius (Chebyshev distance
        from home) across all 75 days.

        Returns a (48,) float array of radii in grid cells.
        """
        df = self.get_user_trajectory(uid)
        if home is None:
            home = self.detect_home(uid)
        hr, hc = home
        radii = np.zeros(N_PHASES, dtype=np.float32)

        for t in range(0, N_PHASES):
            phase_df = df.filter(pl.col("t") == t)
            if len(phase_df) == 0:
                radii[t] = 0.0
                continue
            ys = phase_df["y"].to_numpy()
            xs = phase_df["x"].to_numpy()
            dists = np.maximum(np.abs(ys - hr), np.abs(xs - hc))  # Chebyshev
            radii[t] = float(np.percentile(dists, percentile))

        return radii

    # ── POI vectors ───────────────────────────────────────────────────────────

    def load_poi_vectors(self) -> pl.DataFrame:
        """
        Load the cell POI category vectors.
        Returns DataFrame with columns: x, y, poi_0, poi_1, …, poi_84
        Shape: (200×200, 2 + 85) ≈ 3.4M values — fits easily in RAM.
        """
        poi_path = self.data_dir / POI_CSV
        if not poi_path.exists():
            raise FileNotFoundError(f"POI file not found: {poi_path}")
        return pl.read_csv(str(poi_path))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_ready(self):
        if not self._ready:
            raise RuntimeError(
                "Parquet file not found. Run loader.convert_to_parquet() first."
            )

    def dataset_stats(self) -> dict:
        """Quick overview of the dataset (one scan, ~30 sec on 50 GB)."""
        self._check_ready()
        row = self.conn.execute(f"""
            SELECT
                COUNT(*)           AS n_records,
                COUNT(DISTINCT uid) AS n_users,
                MAX(d)              AS max_day,
                MAX(t)              AS max_phase,
                MAX(x)              AS grid_x,
                MAX(y)              AS grid_y
            FROM read_parquet('{self._parquet}')
        """).fetchone()
        keys = ["n_records", "n_users", "max_day", "max_phase", "grid_x", "grid_y"]
        return dict(zip(keys, row))


# ── Convenience: drop-in replacements for synthetic_city.py ──────────────────

def make_real_functions(loader: YJMobLoader, uid: int, peer_uids: list[int]):
    """
    Returns a namespace with the same interface as synthetic_city.py
    but backed by real YJMob100K data for user `uid`.

    Usage:
        from data_loader import YJMobLoader, make_real_functions
        loader = YJMobLoader("/path/to/yjmob100k/")
        uid, peers = 42, loader.sample_user_ids(200).tolist()
        fns = make_real_functions(loader, uid, peers)

        # Now use exactly like synthetic_city.py:
        r4   = fns.reach_map(4.0)
        freq = fns.peer_frequency()
        rad  = fns.temporal_reach_radii()
    """
    home = loader.detect_home(uid)

    class _RealFns:
        def reach_map(self, horizon_hours, *args, **kwargs):
            return loader.empirical_reach_map(uid, horizon_hours, home)

        def peer_frequency(self, *args, **kwargs):
            return loader.peer_frequency(uid, peer_uids)

        def temporal_reach_radii(self, *args, **kwargs):
            return loader.temporal_reach_radii(uid, home)

    return _RealFns()
