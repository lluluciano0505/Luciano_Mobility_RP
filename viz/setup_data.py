"""
setup_data.py  —  First-time YJMob100K setup.
Run this once after downloading the dataset.

Usage:
    python setup_data.py --data-dir /path/to/yjmob100k/

What it does:
    1. Converts CSV → Parquet (one-time, ~5 min, saves ~40 GB disk)
    2. Sanity-checks the dataset
    3. Creates a 2000-user development sample (< 200 MB)
    4. Generates a test reach map for one user to confirm everything works
"""

import argparse, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import YJMobLoader, GRID


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True,
                        help="Directory containing YJMob100K files")
    parser.add_argument("--sample-size", type=int, default=2000,
                        help="Number of users in the dev sample (default 2000)")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Skip CSV→Parquet conversion if already done")
    args = parser.parse_args()

    loader = YJMobLoader(args.data_dir, memory_limit="8GB")

    # ── Step 1: convert ───────────────────────────────────────────────────────
    if not args.skip_convert:
        print("\n[1/4] Converting CSV → Parquet ...")
        loader.convert_to_parquet()
    else:
        print("[1/4] Skipping conversion (--skip-convert)")

    # ── Step 2: dataset stats ─────────────────────────────────────────────────
    print("\n[2/4] Reading dataset statistics (one pass, ~30 sec) ...")
    stats = loader.dataset_stats()
    print(f"      Records : {stats['n_records']:,}")
    print(f"      Users   : {stats['n_users']:,}")
    print(f"      Days    : {stats['max_day']}")
    print(f"      Phases  : {stats['max_phase']}")
    print(f"      Grid    : {stats['grid_x']+1} × {stats['grid_y']+1}")

    # ── Step 3: create dev sample ─────────────────────────────────────────────
    print(f"\n[3/4] Sampling {args.sample_size} users for development ...")
    sample_uids = loader.sample_user_ids(n=args.sample_size, seed=42)
    sample_path = os.path.join(args.data_dir, "sample_uids.npy")
    np.save(sample_path, sample_uids)
    print(f"      Saved → {sample_path}")

    # Extract and save sample trajectories as a separate parquet
    sample_parquet = os.path.join(args.data_dir, "trajectory_sample.parquet")
    uid_list = ", ".join(str(u) for u in sample_uids)
    loader.conn.execute(f"""
        COPY (
            SELECT * FROM read_parquet('{loader._parquet}')
            WHERE uid IN ({uid_list})
        )
        TO '{sample_parquet}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    size_mb = os.path.getsize(sample_parquet) / 1e6
    print(f"      Sample Parquet: {size_mb:.0f} MB → {sample_parquet}")

    # ── Step 4: test reach map for one user ───────────────────────────────────
    print(f"\n[4/4] Test: computing reach map for user {sample_uids[0]} ...")
    home = loader.detect_home(sample_uids[0])
    r4   = loader.empirical_reach_map(sample_uids[0], horizon_hours=4.0, home=home)
    print(f"      Home cell   : row={home[0]}, col={home[1]}")
    print(f"      Reach map   : shape={r4.shape}, max={r4.max():.3f}, "
          f"nonzero={np.count_nonzero(r4 > 0.05)}")

    print("\n✓  Setup complete. You can now run:")
    print(f"   python run_all.py --data-dir {args.data_dir} --uid {sample_uids[0]}")
    print(f"   (or use any uid from {sample_path})")


if __name__ == "__main__":
    main()
