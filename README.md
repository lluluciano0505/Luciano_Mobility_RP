# Recovering the Structure of Constraint from Mobility Data

> Can we recover *what stops people from moving* — empirically, from trajectory data — instead of assuming it in advance?

This repository hosts the research, code, and writing behind a PhD project at the intersection of **human mobility science** and **time geography**. The goal is to take a question that trajectory data has never answered, and make it answerable.

---

## The one-sentence version

For decades, mobility research has measured *how* people move with remarkable precision — but treated the structural forces that *constrain* that movement as a black box. This project tries to open the box, by reformulating constraint into something a model can actually recover from data.

## The core idea

Every place a person did **not** visit hides in one of two states that look identical in raw data:

| State | Meaning | What it reveals |
|-------|---------|-----------------|
| **Visited** | They went there | Directly observed |
| **Accessible-but-unvisited** | Within reach, but skipped | **Preference** (chose not to) |
| **Constrained-unreachable** | Out of feasible reach | **Structural constraint** (could not) |

The whole project is, at heart, a single hard problem:

> **How do you separate "didn't want to" from "couldn't"** — when both look like the same blank space on the map?

## How the project answers it

**Study 1 — Identification.** Learn a contrastive sequence embedding over trajectories whose latent space-time probability distribution acts as an *empirical space-time prism*. Separate the two non-visit states using three independent signals:
- **Geometry** — space-time prisms bound what is physically reachable.
- **Perturbation** — an exogenous shock (an emergency-period mobility regime) makes constraints move while preferences stay still.
- **Semantics** — a person's visiting profile defines what they *should* want, exposing mismatches between need and reach.

**Study 2 — Interpretation.** For events identified as constrained, use POI semantics to ask not *what type* of constraint (à la Hägerstrand's capability/coupling/authority), but **which class of urban opportunity a person is structurally excluded from** — producing a *semantic map of accessibility inequality*.

## Why it's testable, not just clever

The strong validation claim: if the recovered constraint structure is real, it should be able to **regenerate known macro-level laws** — reproducing Song et al.'s (2010) predictability ceiling *without being told it*. That is much harder to fake than a before/after comparison.

## Data

- **Primary:** [YJMob100K](https://www.nature.com/articles/s41597-024-03237-9) — 100,000 individuals, 75 days, a major Japanese metro. Ships with an emergency-period perturbation and cell-level POI vectors. *(Known limits: 500 m grid, 30-min bins, anonymized geography — addressed explicitly in the proposal.)*
- **Comparison:** a European city (e.g. Paris) for a contrasting regulatory regime, to separate jurisdiction-dependent constraints from universal ones.

## Repository structure

```
.
├── README.md                  # you are here
├── docs/
│   └── why-this-research.md    # the long-form motivation (start here if you have 5 min)
├── proposal/                   # full PhD research proposal
├── notebooks/                  # exploratory analysis, prism construction
├── src/                        # models: contrastive embedding, prism estimation
└── data/                       # loaders + preprocessing (no raw data committed)
```

## Background

This builds on prior work applying spatio-temporal sequence models (LSTM, contrastive learning), stay-point detection, and POI spatial joins to the Microsoft GeoLife dataset (home-return dynamics, mobility clustering) and a two-layer LSTM flow-prediction model. This project extends that toolkit from *prediction* toward *causal-structural recovery*.

---

*Read [`docs/why-this-research.md`](docs/why-this-research.md) for the full story behind the question.*
