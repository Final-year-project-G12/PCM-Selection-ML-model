# 01 — Project Context and Verification

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Context
Assam is one of four states in the PCM-selection study. This folder runs the same Phase 2–4 implementation as Rajasthan and Tamil Nadu: their `cluster_lib.py` is byte-identical, and so is the K-selection rule. Only file names and Assam-specific settings differ:
- the design basis;
- the IMD seasons;
- the mains rule.

## Verification of every step after the 80-point grid (2026-11-28)
The 80-point population-weighted grid is the user-confirmed input. Every later step was checked against the raw files in `data/raw/`; nothing was re-downloaded.

| Step | Check | Result |
|---|---|---|
| `00b` sun times | rebuilt from scratch | identical to the stored table (0 s difference) |
| `00c`, `01`, `01b` (elevation, downloads) | code compared with Rajasthan | same logic; raw files match all 80 points |
| `02_combine` ERA5 + NASA POWER sun-event table | rebuilt from raw; timestamp conventions measured from raw | the original code reproduces exactly, but pairs the two sources one hour apart. **Fixed** ([03](03_PHASE_1_DATA_COLLECTION.md)) |
| `02b` NASA POWER daily table | rebuilt from raw | identical (292,160 point-days) |
| Whole pipeline after the `02_combine` fix | full rerun | identical results: regimes, medoids, feasible PCMs, MCDM Top-3 and scores, Monte-Carlo %, physics ρ |
| Pipeline run inside this folder | full rerun from `data/raw` | 13 key result files identical to the development copy |

## Defects found in the ported Rajasthan code while running it on Assam (all fixed)
See [13](13_REPRODUCIBILITY_AND_CODE_CHANGES.md) for the full list.
- **Hour alignment in `02_combine`:** ERA5 hour-ending vs NASA POWER hour-starting labels ([03](03_PHASE_1_DATA_COLLECTION.md)).
- **Season names:** Rajasthan's Winter / Summer / Monsoon / Retreat vs Assam's IMD Winter / Pre-Monsoon / Monsoon / Post-Monsoon. Before the fix:
  - GHI quantile mapping skipped Pre- and Post-Monsoon;
  - Level B and the seasonal sensitivity saw only 2 seasons.

  After the fix, the partition is unchanged.
- **Mains rule in the seasonal script:** Ta − 2 → Assam's max(5, Ta − 6).
- **Plot scripts:**
  - Rajasthan map extent (empty regime map);
  - a K-diagnostic figure that refit a different model;
  - a schematic tank plot with a Rajasthan ambient curve (replaced by simulation output);
  - a survivor count that counted rows;
  - a duplicate merge that skipped a figure.
