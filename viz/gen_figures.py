"""
gen_figures.py  —  clean figures for prism-blog
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import polars as pl
import duckdb
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter
from collections import Counter
from pathlib import Path

DATA_DIR = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/data/yjmob100k")
OUT_DIR  = Path("/Users/luchieeoo/Documents/GitHub/prism-blog/public/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARQUET = DATA_DIR / "trajectory_sample.parquet"
GRID = 201; N_PHASES = 48
BG   = "#F8F7F4"

PERSONAS = {
    446:   ("Regular Commuter",    "#E07B39"),
    51557: ("Night Worker",        "#2E6FA3"),
    9960:  ("Long-Range Explorer", "#3A9EA5"),
    47707: ("Hyper-Local",         "#7B5EA7"),
}

conn = duckdb.connect(":memory:")
conn.execute("SET memory_limit='6GB'")

uid_list = ", ".join(str(u) for u in PERSONAS)
print("Loading trajectories...")
arrow = conn.execute(f"""
    SELECT uid, d, t, x, y FROM read_parquet('{PARQUET}')
    WHERE uid IN ({uid_list}) ORDER BY uid, d, t
""").arrow()
all_df = pl.from_arrow(arrow)
print("Done.\n")

# ── Helpers ────────────────────────────────────────────────────────────────────

def detect_home(df: pl.DataFrame) -> tuple[int, int]:
    """
    Robust home detection: for each day find the most-visited cell,
    then return the cell that was daily-modal most often.
    Falls back to overall mode if no clear winner.
    """
    days = df["d"].unique().to_list()
    daily_modes = []
    for day in days:
        sub = df.filter(pl.col("d") == day)
        if len(sub) == 0:
            continue
        top = (sub.group_by(["y", "x"])
               .agg(pl.len().alias("n"))
               .sort("n", descending=True)
               .row(0))
        daily_modes.append((top[0], top[1]))
    if not daily_modes:
        top = (df.group_by(["y", "x"])
               .agg(pl.len().alias("n"))
               .sort("n", descending=True)
               .row(0))
        return int(top[0]), int(top[1])
    (hy, hx), _ = Counter(daily_modes).most_common(1)[0]
    return int(hy), int(hx)

def cheb(ys, xs, hy, hx):
    return np.maximum(np.abs(ys - hy), np.abs(xs - hx)).astype(float)

def temporal_radii(df, hy, hx, pct=75):
    r = np.zeros(N_PHASES)
    for t in range(N_PHASES):
        sub = df.filter(pl.col("t") == t)
        if len(sub) == 0:
            continue
        d = cheb(sub["y"].to_numpy(), sub["x"].to_numpy(), hy, hx)
        r[t] = np.percentile(d, pct)
    return r

def reach_heatmap(df, hy, hx, sigma=2.0):
    grid = np.zeros((GRID, GRID), dtype=np.float32)
    for x, y in zip(df["x"].to_numpy(), df["y"].to_numpy()):
        if 0 <= y < GRID and 0 <= x < GRID:
            grid[y, x] += 1
    grid = gaussian_filter(grid.astype(float), sigma=sigma)
    if grid.max() > 0:
        grid /= grid.max()
    return grid.astype(np.float32)

def crop(rmap, hy, hx, margin=12):
    ys, xs = np.where(rmap > 0.03)
    if len(ys) == 0:
        return rmap, 0, 0
    y0 = max(0, ys.min() - margin)
    y1 = min(GRID, ys.max() + margin)
    x0 = max(0, xs.min() - margin)
    x1 = min(GRID, xs.max() + margin)
    return rmap[y0:y1, x0:x1], y0, x0

def hex_to_rgba(h, a):
    r, g, b = int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)
    return f"rgba({r},{g},{b},{a})"

def phase_color(t, color, rad, max_r):
    # Encode radius magnitude only — no constraint-type assumptions
    intensity = rad[t] / (max_r + 1e-6)
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    # Blend from light (low radius) to full color (high radius)
    lr = int(r + (248 - r) * (1 - intensity))
    lg = int(g + (247 - g) * (1 - intensity))
    lb = int(b + (244 - b) * (1 - intensity))
    return f"rgb({lr},{lg},{lb})"

# Pre-compute all data
data = {}
for uid, (label, color) in PERSONAS.items():
    df = all_df.filter(pl.col("uid") == uid).drop("uid")
    hy, hx = detect_home(df)
    rad  = temporal_radii(df, hy, hx)
    rmap = reach_heatmap(df, hy, hx)
    cropped, y0, x0 = crop(rmap, hy, hx)
    data[uid] = dict(df=df, hy=hy, hx=hx, rad=rad, rmap=rmap,
                     cropped=cropped, y0=y0, x0=x0, label=label, color=color)
    print(f"  uid={uid} ({label}): home=({hy},{hx})")

# ── Figure 1: 4-person clock ring overview ────────────────────────────────────
print("\nGenerating overview_clocks.html ...")

fig = make_subplots(
    rows=1, cols=4,
    specs=[[{"type":"polar"}]*4],
    column_widths=[0.25]*4,
    horizontal_spacing=0.02,
)

polar_keys = ["", "2", "3", "4"]
for i, (uid, d) in enumerate(data.items()):
    rad = d["rad"]
    color = d["color"]
    label = d["label"]
    col = i + 1

    angles = list(np.arange(N_PHASES) / N_PHASES * 360) + [0]
    r_vals = list(rad) + [rad[0]]

    # Filled shape
    fig.add_trace(go.Scatterpolar(
        r=r_vals, theta=angles, mode="lines", fill="toself",
        line=dict(color=color, width=2.5),
        fillcolor=hex_to_rgba(color, 0.2),
        name=label, showlegend=True,
    ), row=1, col=col)

    # Spokes coloured by radius magnitude only
    max_r = rad.max()
    for t in range(N_PHASES):
        ang = t / N_PHASES * 360
        fig.add_trace(go.Scatterpolar(
            r=[0, rad[t]], theta=[ang, ang],
            mode="lines",
            line=dict(color=phase_color(t, color, rad, max_r), width=1.5),
            opacity=0.85, showlegend=False,
        ), row=1, col=col)

    key = polar_keys[i]
    fig.update_layout(**{f"polar{key}": dict(
        radialaxis=dict(
            visible=True, showticklabels=False,
            gridcolor="#E8E5E0", gridwidth=0.5,
        ),
        angularaxis=dict(
            tickmode="array",
            tickvals=[0, 90, 180, 270],
            ticktext=["0h", "6h", "12h", "18h"],
            direction="clockwise", rotation=90,
            tickfont=dict(size=9, color="#888"),
            gridcolor="#E8E5E0", gridwidth=0.5,
        ),
        bgcolor=BG,
    )})

    # Label below via annotation
    fig.add_annotation(
        text=f"<b>{label}</b><br><span style='color:#999;font-size:9px'>uid {uid} · home ({d['hy']},{d['hx']})</span>",
        xref="paper", yref="paper",
        x=(i + 0.5) / 4, y=-0.05,
        showarrow=False,
        font=dict(size=11, color="#333", family="Arial"),
        xanchor="center",
    )

fig.update_layout(
    paper_bgcolor=BG,
    height=420,
    margin=dict(t=40, b=80, l=20, r=20),
    showlegend=False,
    title=dict(
        text="24-Hour Reach Ring — 4 users, 75 days",
        font=dict(size=12, color="#444", family="Arial"),
        x=0.5,
    ),
)
fig.write_html(str(OUT_DIR / "overview_clocks.html"), include_plotlyjs="cdn")
print("  → overview_clocks.html")

# ── Figure 2: 4-person reach maps overview ────────────────────────────────────
print("Generating overview_maps.html ...")

fig2 = make_subplots(
    rows=1, cols=4,
    subplot_titles=[f"<b>{d['label']}</b><br><span style='font-size:9px;color:#999'>uid {uid}</span>"
                    for uid, d in data.items()],
    horizontal_spacing=0.04,
)

for i, (uid, d) in enumerate(data.items()):
    col = i + 1
    fig2.add_trace(go.Heatmap(
        z=d["cropped"],
        colorscale=[[0, BG], [0.15, "#C7DCF0"], [0.5, "#2E6FA3"], [1, "#1A4E7A"]],
        showscale=False, zmin=0, zmax=1,
    ), row=1, col=col)
    fig2.add_trace(go.Scatter(
        x=[d["hx"] - d["x0"]], y=[d["hy"] - d["y0"]],
        mode="markers+text",
        marker=dict(symbol="star", size=12, color=d["color"],
                    line=dict(color="white", width=1.5)),
        text=["home"], textposition="top center",
        textfont=dict(size=8, color=d["color"]),
        showlegend=False,
    ), row=1, col=col)

fig2.update_xaxes(visible=False)
fig2.update_yaxes(visible=False, scaleanchor=None)
fig2.update_layout(
    paper_bgcolor=BG, plot_bgcolor=BG,
    height=380,
    margin=dict(t=60, b=20, l=10, r=10),
    font=dict(family="Arial"),
    title=dict(
        text="75-Day Reach Map — empirical lower bound on reachable area",
        font=dict(size=12, color="#444", family="Arial"),
        x=0.5,
    ),
)
fig2.write_html(str(OUT_DIR / "overview_maps.html"), include_plotlyjs="cdn")
print("  → overview_maps.html")

# ── Figure 3–6: Individual portraits (2-panel: map + clock) ───────────────────

def make_portrait(uid):
    d = data[uid]
    label = d["label"]
    color = d["color"]
    rad   = d["rad"]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type":"xy"}, {"type":"polar"}]],
        column_widths=[0.55, 0.45],
        subplot_titles=["Reach map (75 days)", "24h clock ring"],
        horizontal_spacing=0.06,
    )

    # Left: reach map
    fig.add_trace(go.Heatmap(
        z=d["cropped"],
        colorscale=[[0, BG],[0.15,"#C7DCF0"],[0.5,"#2E6FA3"],[1,"#1A4E7A"]],
        showscale=True, zmin=0, zmax=1,
        colorbar=dict(
            title=dict(text="visit density", font=dict(size=9)),
            thickness=10, len=0.6,
            tickfont=dict(size=8),
            x=0.52,
        ),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[d["hx"] - d["x0"]], y=[d["hy"] - d["y0"]],
        mode="markers+text",
        marker=dict(symbol="star", size=14, color=color,
                    line=dict(color="white", width=2)),
        text=["home"], textposition="top center",
        textfont=dict(size=9, color="#333"),
        showlegend=False,
    ), row=1, col=1)

    # Right: clock ring
    angles = list(np.arange(N_PHASES) / N_PHASES * 360) + [0]
    r_vals = list(rad) + [rad[0]]

    fig.add_trace(go.Scatterpolar(
        r=r_vals, theta=angles, mode="lines", fill="toself",
        line=dict(color=color, width=2.5),
        fillcolor=hex_to_rgba(color, 0.18),
        showlegend=False,
    ), row=1, col=2)

    # Spokes coloured by radius magnitude only
    max_r = rad.max()
    for t in range(N_PHASES):
        ang = t / N_PHASES * 360
        fig.add_trace(go.Scatterpolar(
            r=[0, rad[t]], theta=[ang, ang], mode="lines",
            line=dict(color=phase_color(t, color, rad, max_r), width=2),
            opacity=0.85, showlegend=False,
        ), row=1, col=2)

    fig.update_layout(**{"polar2": dict(
        radialaxis=dict(
            visible=True, showticklabels=False,
            gridcolor="#E0DDD8", gridwidth=0.5,
        ),
        angularaxis=dict(
            tickmode="array",
            tickvals=[0, 90, 180, 270],
            ticktext=["0h", "6h", "12h", "18h"],
            direction="clockwise", rotation=90,
            tickfont=dict(size=10, color="#777"),
            gridcolor="#E0DDD8",
        ),
        bgcolor=BG,
    )})

    fig.update_xaxes(visible=False, row=1, col=1)
    fig.update_yaxes(visible=False, row=1, col=1)

    fig.update_layout(
        title=dict(
            text=f"<b>{label}</b>  ·  uid {uid}  ·  home ({d['hy']},{d['hx']})",
            font=dict(size=12, color="#333", family="Arial"),
        ),
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=460,
        margin=dict(t=55, b=20, l=10, r=10),
        font=dict(family="Arial"),
        showlegend=False,
    )
    return fig

for uid in PERSONAS:
    print(f"  Generating portrait_{uid}.html ...")
    fig = make_portrait(uid)
    fig.write_html(str(OUT_DIR / f"portrait_{uid}.html"), include_plotlyjs="cdn")

print("\nAll figures done →", OUT_DIR)
