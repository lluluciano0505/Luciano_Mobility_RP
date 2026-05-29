"""
train_pilot.py — LSTM mobility model on 2000-user YJMob100K pilot sample.

Architecture:
  - Individual embedding e_i: Embedding(n_users, 32)
  - Per-step input: [x/201, y/201, phase_emb(16), e_i(32)] = 50-dim
  - LSTM: 2 layers, hidden=128
  - Factorized output: head_x → 201 logits, head_y → 201 logits (predict absolute x, y)

Saves to models/: pilot_model.pt, pilot_uid_map.pkl, pilot_embeddings.npy
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import numpy as np
import polars as pl
import duckdb
import pickle
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

DATA_DIR  = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/data/yjmob100k")
MODEL_DIR = Path("/Users/luchieeoo/Documents/GitHub/Luciano_Mobility_RP/models")
MODEL_DIR.mkdir(exist_ok=True)

PARQUET  = DATA_DIR / "trajectory_sample.parquet"
GRID     = 201
N_PHASES = 48
D_EMBED  = 32
D_HIDDEN = 128
N_LAYERS = 2
K_CTX    = 8
BATCH    = 4096
EPOCHS   = 10
LR       = 3e-3

device = torch.device("mps" if torch.backends.mps.is_available() else
                       "cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ── Data ───────────────────────────────────────────────────────────────────────

def load_sequences():
    conn = duckdb.connect(":memory:")
    conn.execute("SET memory_limit='6GB'")
    uids = np.load(DATA_DIR / "sample_uids.npy").tolist()
    uid_str = ", ".join(str(u) for u in uids)
    print(f"Loading {len(uids)} users from Parquet...")
    arrow = conn.execute(f"""
        SELECT uid, d, t, x, y FROM read_parquet('{PARQUET}')
        WHERE uid IN ({uid_str})
        ORDER BY uid, d, t
    """).arrow()
    df = pl.from_arrow(arrow)
    print(f"  {len(df):,} records loaded.")

    sequences, uid_map = {}, {}
    for i, uid in enumerate(sorted(df["uid"].unique().to_list())):
        uid_map[uid] = i
        sub = df.filter(pl.col("uid") == uid).sort(["d", "t"])
        sequences[uid] = list(zip(sub["t"].to_list(), sub["x"].to_list(), sub["y"].to_list()))

    return sequences, uid_map, df


class MobilityDataset(Dataset):
    def __init__(self, sequences, uid_map):
        self.samples = []
        for uid, seq in sequences.items():
            idx = uid_map[uid]
            for i in range(len(seq) - K_CTX):
                ctx = seq[i:i + K_CTX]
                nxt = seq[i + K_CTX]
                self.samples.append((
                    idx,
                    [c[0] for c in ctx],   # phases
                    [c[1] for c in ctx],   # xs
                    [c[2] for c in ctx],   # ys
                    nxt[1], nxt[2],        # target x, y
                ))

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        idx, phases, xs, ys, tx, ty = self.samples[i]
        return (
            torch.tensor(idx, dtype=torch.long),
            torch.tensor(phases, dtype=torch.long),
            torch.tensor(xs, dtype=torch.float32) / GRID,
            torch.tensor(ys, dtype=torch.float32) / GRID,
            torch.tensor(tx, dtype=torch.long),
            torch.tensor(ty, dtype=torch.long),
        )


# ── Model ──────────────────────────────────────────────────────────────────────

class MobilityLSTM(nn.Module):
    def __init__(self, n_users):
        super().__init__()
        self.user_emb  = nn.Embedding(n_users, D_EMBED)
        self.phase_emb = nn.Embedding(N_PHASES, 16)
        d_in = 2 + 16 + D_EMBED  # pos(2) + phase(16) + user_emb(32) = 50
        self.lstm   = nn.LSTM(d_in, D_HIDDEN, N_LAYERS, batch_first=True, dropout=0.1)
        self.head_x = nn.Linear(D_HIDDEN, GRID)
        self.head_y = nn.Linear(D_HIDDEN, GRID)

    def forward(self, uid_idx, phases, xs, ys):
        e   = self.user_emb(uid_idx).unsqueeze(1).expand(-1, K_CTX, -1)  # (B,K,32)
        ph  = self.phase_emb(phases)                                       # (B,K,16)
        pos = torch.stack([xs, ys], dim=-1)                               # (B,K,2)
        out, _ = self.lstm(torch.cat([pos, ph, e], dim=-1))
        last = out[:, -1, :]
        return self.head_x(last), self.head_y(last)


# ── Train ──────────────────────────────────────────────────────────────────────

def train():
    sequences, uid_map, df = load_sequences()
    n_users = len(uid_map)
    print(f"Building dataset ({n_users} users)...")

    dataset = MobilityDataset(sequences, uid_map)
    loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True,
                         num_workers=0, pin_memory=False)
    print(f"  {len(dataset):,} samples  |  {len(loader)} batches/epoch")

    model     = MobilityLSTM(n_users).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=len(loader), epochs=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining {EPOCHS} epochs on {device} ...")
    print(f"  (baseline cross-entropy ≈ {np.log(GRID):.2f}  — random prediction)")
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for uid_idx, phases, xs, ys, tx, ty in loader:
            uid_idx = uid_idx.to(device); phases = phases.to(device)
            xs = xs.to(device); ys = ys.to(device)
            tx = tx.to(device); ty = ty.to(device)
            lx, ly = model(uid_idx, phases, xs, ys)
            loss = (criterion(lx, tx) + criterion(ly, ty)) / 2
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            total += loss.item()
        print(f"  Epoch {epoch+1:02d}/{EPOCHS}  loss={total/len(loader):.4f}")

    # Save
    torch.save(model.state_dict(), MODEL_DIR / "pilot_model.pt")
    with open(MODEL_DIR / "pilot_uid_map.pkl", "wb") as f:
        pickle.dump(uid_map, f)
    emb = model.user_emb.weight.detach().cpu().numpy()
    np.save(MODEL_DIR / "pilot_embeddings.npy", emb)
    print(f"\nSaved to {MODEL_DIR}/")
    return model, uid_map, df


if __name__ == "__main__":
    train()
