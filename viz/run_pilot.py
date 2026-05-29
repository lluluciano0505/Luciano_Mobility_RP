"""
run_pilot.py — Monte Carlo rollout + peer k-NN → classification figures.

Loads trained model, runs inference for 4 test users, generates:
  pilot_classification_<uid>.html  — 3-panel: observed | model P(reach) | classification
  pilot_overview.html              — side-by-side model reach for all 4 users

Requires: train_pilot.py to have been run first.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import polars as pl
import duckdb
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter
from collections import Counter
from pathlib import Path

from train_pilot import MobilityLSTM, K_CTX, GRID, N_PHASES, D_EMBED, D_HIDDEN, N_LAYERS, device

DATA_DIR  = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/data/yjmob100k")
MODEL_DIR = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/models")
OUT_DIR   = Path("/Users/luchieeoo/Documents/GitHub/prism-blog/public/plots")
PARQUET   = DATA_DIR / "trajectory_sample.parquet"
BG = "#F8F7F4"

TEST_UIDS = {
    446:   ("Regular Commuter",    "#E07B39"),
    51557: ("Night Worker",        "#2E6FA3"),
    9960:  ("Long-Range Explorer", "#3A9EA5"),
    47707: ("Hyper-Local",         "#7B5EA7"),
}

K_PEERS      = 50
REACH_THRESH = 0.0008  # model density threshold (fraction of peak)
PEER_THRESH  = 3       # raw count threshold for peer visits


# ── Helpers ────────────────────────────────────────────────────────────────────

def detect_home(df):
    days = df["d"].unique().to_list()
    daily_modes = []
    for day in days:
        sub = df.filter(pl.col("d") == day)
        if len(sub) == 0: continue
        top = sub.group_by(["y","x"]).agg(pl.len().alias("n")).sort("n", descending=True).row(0)
        daily_modes.append((top[0], top[1]))
    if not daily_modes:
        top = df.group_by(["y","x"]).agg(pl.len().alias("n")).sort("n", descending=True).row(0)
        return int(top[0]), int(top[1])
    (hy, hx), _ = Counter(daily_modes).most_common(1)[0]
    return int(hy), int(hx)

def empirical_map(df, sigma=1.5):
    grid = np.zeros((GRID, GRID), dtype=np.float32)
    for x, y in zip(df["x"].to_numpy(), df["y"].to_numpy()):
        if 0 <= y < GRID and 0 <= x < GRID:
            grid[y, x] += 1
    grid = gaussian_filter(grid.astype(float), sigma=sigma)
    if grid.max() > 0: grid /= grid.max()
    return grid.astype(np.float32)

def crop(arr, extra=None, margin=12):
    masks = [arr > 0.02]
    if extra is not None:
        masks.append(extra > REACH_THRESH)
    combined = np.any(masks, axis=0)
    ys, xs = np.where(combined)
    if len(ys) == 0: return arr, 0, 0, GRID, GRID
    y0 = max(0, ys.min() - margin)
    y1 = min(GRID, ys.max() + margin)
    x0 = max(0, xs.min() - margin)
    x1 = min(GRID, xs.max() + margin)
    return y0, x0, y1, x1


# ── Model density: aggregate predicted distributions over real trajectory ──────

def model_density(model, uid_idx, df_user, batch_sz=512):
    """
    For each position in the user's real trajectory, ask the model:
    'given this context, where would the next step be?'
    Accumulate the probability distributions → model's expected reach density.
    This uses real history as conditioning, so different users get different maps.
    """
    model.eval()
    seq = list(zip(df_user.sort(["d","t"])["t"].to_list(),
                   df_user.sort(["d","t"])["x"].to_list(),
                   df_user.sort(["d","t"])["y"].to_list()))

    density = np.zeros((GRID, GRID), dtype=np.float64)
    n_steps = 0

    # Process in batches for speed
    contexts = []
    for i in range(K_CTX, len(seq)):
        ctx = seq[i - K_CTX:i]
        contexts.append(ctx)

    for b_start in range(0, len(contexts), batch_sz):
        batch = contexts[b_start:b_start + batch_sz]
        B = len(batch)
        uid_t = torch.tensor([uid_idx] * B, dtype=torch.long, device=device)
        ph_t  = torch.tensor([[c[0] for c in ctx] for ctx in batch],
                              dtype=torch.long, device=device)
        xs_t  = torch.tensor([[c[1]/GRID for c in ctx] for ctx in batch],
                              dtype=torch.float32, device=device)
        ys_t  = torch.tensor([[c[2]/GRID for c in ctx] for ctx in batch],
                              dtype=torch.float32, device=device)

        with torch.no_grad():
            lx, ly = model(uid_t, ph_t, xs_t, ys_t)
            px = torch.softmax(lx, dim=1).cpu().numpy()  # (B, 201)
            py = torch.softmax(ly, dim=1).cpu().numpy()  # (B, 201)

        for i in range(B):
            density += np.outer(py[i], px[i])  # (201,201) joint, factorized
            n_steps += 1

    if n_steps > 0:
        density /= n_steps
    if density.max() > 0:
        density /= density.max()
    return density.astype(np.float32)


# ── Peer analysis ─────────────────────────────────────────────────────────────

def peer_visit_map(peer_uids, all_df):
    grid = np.zeros((GRID, GRID), dtype=np.float32)
    for uid in peer_uids:
        sub = all_df.filter(pl.col("uid") == uid)
        for x, y in zip(sub["x"].to_numpy(), sub["y"].to_numpy()):
            if 0 <= y < GRID and 0 <= x < GRID:
                grid[y, x] += 1
    return grid  # raw visit counts


def classify(test_uid, all_df, model_reach, peer_counts):
    """0=bg, 1=visited, 2=preference (reachable, not visited), 3=constrained"""
    test_df = all_df.filter(pl.col("uid") == test_uid)
    visited = np.zeros((GRID, GRID), dtype=bool)
    for x, y in zip(test_df["x"].to_list(), test_df["y"].to_list()):
        if 0 <= y < GRID and 0 <= x < GRID:
            visited[y, x] = True

    reachable    = model_reach > REACH_THRESH
    peer_reach   = peer_counts > PEER_THRESH
    not_visited  = ~visited

    cls = np.zeros((GRID, GRID), dtype=np.int8)
    cls[visited] = 1
    cls[not_visited & (reachable | peer_reach)] = 2   # preference
    # constrained = within activity bounding box, not reachable by anyone
    # (show only within a radius to avoid filling the whole map with "constrained")
    ys, xs = np.where(visited)
    if len(ys):
        cy, cx = int(ys.mean()), int(xs.mean())
        radius = max(int(np.percentile(np.maximum(np.abs(ys - cy), np.abs(xs - cx)), 90)), 20)
        yy, xx = np.ogrid[:GRID, :GRID]
        inbox = (np.maximum(np.abs(yy - cy), np.abs(xx - cx)) <= radius * 1.5)
        cls[not_visited & ~reachable & ~peer_reach & inbox] = 3

    return cls


# ── Figure helpers ────────────────────────────────────────────────────────────

def discrete_colorscale():
    # 0=bg, 1=visited(blue), 2=preference(orange), 3=constrained(muted purple)
    # zmin=0, zmax=3 → values map to [0,1] as v/3
    eps = 0.01
    return [
        [0,       BG],
        [1/3-eps, BG],
        [1/3,     "#2E6FA3"],
        [2/3-eps, "#2E6FA3"],
        [2/3,     "#E07B39"],
        [1-eps,   "#E07B39"],
        [1,       "#C0B8D0"],
    ]

BLUE_SCALE = [[0, BG],[0.12,"#C7DCF0"],[0.5,"#2E6FA3"],[1,"#1A4E7A"]]
TEAL_SCALE = [[0, BG],[0.08,"#D4EAD4"],[0.4,"#3A9EA5"],[1,"#1A5C6E"]]


def make_portrait(uid, label, color, emp, model_reach, cls_map, hy, hx):
    y0, x0, y1, x1 = crop(emp, model_reach)
    e  = emp[y0:y1, x0:x1]
    m  = model_reach[y0:y1, x0:x1]
    c  = cls_map[y0:y1, x0:x1].astype(float)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Observed (lower bound)", "Model P(reach)", "Preference · Constrained"],
        horizontal_spacing=0.04,
    )

    def home_marker(col_i):
        if x0 <= hx < x1 and y0 <= hy < y1:
            fig.add_trace(go.Scatter(
                x=[hx - x0], y=[hy - y0], mode="markers",
                marker=dict(symbol="star", size=10, color=color,
                            line=dict(color="white", width=1.5)),
                showlegend=False,
            ), row=1, col=col_i)

    # Panel 1: empirical
    fig.add_trace(go.Heatmap(z=e, colorscale=BLUE_SCALE,
                             showscale=False, zmin=0, zmax=1), row=1, col=1)
    home_marker(1)

    # Panel 2: model reach
    fig.add_trace(go.Heatmap(z=m, colorscale=TEAL_SCALE,
                             showscale=False, zmin=0, zmax=max(m.max(), 0.001)), row=1, col=2)
    home_marker(2)

    # Panel 3: classification
    fig.add_trace(go.Heatmap(z=c, colorscale=discrete_colorscale(),
                             showscale=False, zmin=0, zmax=3), row=1, col=3)
    home_marker(3)

    # Legend annotation
    legend_html = (
        "<span style='color:#2E6FA3'>■ visited</span>  "
        "<span style='color:#E07B39'>■ preference</span>  "
        "<span style='color:#C0B8D0'>■ constrained</span>"
    )
    fig.add_annotation(
        text=legend_html, xref="paper", yref="paper",
        x=0.99, y=-0.06, showarrow=False,
        font=dict(size=9, family="Arial"), xanchor="right",
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        title=dict(text=f"<b>{label}</b>  ·  uid {uid}  ·  home ({hy},{hx})",
                   font=dict(size=12, color="#333", family="Arial")),
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=360,
        margin=dict(t=60, b=50, l=10, r=10),
        font=dict(family="Arial"),
        showlegend=False,
    )
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load model
    print("Loading model...")
    with open(MODEL_DIR / "pilot_uid_map.pkl", "rb") as f:
        uid_map = pickle.load(f)
    embeddings = np.load(MODEL_DIR / "pilot_embeddings.npy")

    model = MobilityLSTM(len(uid_map)).to(device)
    model.load_state_dict(torch.load(MODEL_DIR / "pilot_model.pt", map_location=device))
    model.eval()
    print(f"  {len(uid_map)} users in model  |  embedding shape: {embeddings.shape}")

    # Load all trajectory data (need for peer analysis)
    print("Loading trajectory data for peer analysis...")
    conn = duckdb.connect(":memory:")
    conn.execute("SET memory_limit='6GB'")
    all_uids = np.load(DATA_DIR / "sample_uids.npy").tolist()
    uid_str = ", ".join(str(u) for u in all_uids)
    arrow = conn.execute(f"""
        SELECT uid, d, t, x, y FROM read_parquet('{PARQUET}')
        WHERE uid IN ({uid_str}) ORDER BY uid, d, t
    """).arrow()
    all_df = pl.from_arrow(arrow)
    print(f"  {len(all_df):,} records")

    # Process each test user
    for uid, (label, color) in TEST_UIDS.items():
        print(f"\n── uid={uid} ({label}) ──")

        if uid not in uid_map:
            print(f"  WARNING: uid={uid} not in uid_map — skipping")
            continue

        uid_idx = uid_map[uid]
        test_df = all_df.filter(pl.col("uid") == uid)
        hy, hx  = detect_home(test_df)
        print(f"  home=({hy},{hx})")

        # Empirical reach
        emp = empirical_map(test_df)

        # Model density (aggregate predicted distributions over real trajectory)
        print(f"  Computing model density ({len(test_df)} steps)...")
        mc = model_density(model, uid_idx, test_df)
        n_reachable = int((mc > REACH_THRESH).sum())
        n_visited   = int((test_df.select(["x","y"]).unique().height))
        print(f"  visited={n_visited} cells  |  model-reachable={n_reachable} cells")

        # Peer k-NN by embedding distance
        emb_i = embeddings[uid_idx]
        dists = np.linalg.norm(embeddings - emb_i, axis=1)
        dists[uid_idx] = np.inf
        peer_indices = set(np.argsort(dists)[:K_PEERS].tolist())
        peer_uids = [u for u, i in uid_map.items() if i in peer_indices]
        peer_counts = peer_visit_map(peer_uids, all_df)
        print(f"  {len(peer_uids)} peers found")

        # Classification
        cls = classify(uid, all_df, mc, peer_counts)
        n_pref  = int((cls == 2).sum())
        n_const = int((cls == 3).sum())
        print(f"  preference={n_pref} cells  |  constrained={n_const} cells")

        # Figure
        fig = make_portrait(uid, label, color, emp, mc, cls, hy, hx)
        out = OUT_DIR / f"pilot_{uid}.html"
        fig.write_html(str(out), include_plotlyjs="cdn")
        print(f"  → {out.name}")

    print("\nAll pilot figures done.")


if __name__ == "__main__":
    main()
