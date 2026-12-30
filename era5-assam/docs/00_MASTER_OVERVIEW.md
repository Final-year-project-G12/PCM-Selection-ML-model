# 00 — Master Overview: Assam Objective 1 (v2)

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Objective 1.** Build a climate-region-aware recommendation framework. It clusters large-scale meteorological data and uses multi-criteria decision-making to identify the Top-2/Top-3 PCM candidates for each climatic region.

**What this is.** Assam Objective 1, built with the same Phase 2–4 implementation as Rajasthan and Tamil Nadu. Rajasthan's scripts are run on the Assam data, changing only file names and Assam-specific settings (design basis, IMD seasons, mains rule). Every step after the 80-point grid was verified against the raw data; see [01](01_PROJECT_CONTEXT_AND_VERIFICATION.md).

## Phase map (Rajasthan numbering)
| Phase | What | Scripts | Document |
|---|---|---|---|
| 1 | Data collection: grid, sun times, ERA5 + NASA POWER downloads, sun-event table (hour-aligned), daily table, agreement | `00a`, `00b`, `00c`, `00_unzip`, `01`, `01b`, `02_combine_assam.py`, `02b`, `03b_agreement_analysis.py`, `00d`, `PLOTSV2/phase1_data_collection_assam.py` | [03](03_PHASE_1_DATA_COLLECTION.md) |
| 2 | Preprocessing and QC | `00_adapt_daily…`, `04_preprocess_assam.py` | [04](04_PHASE_2_PREPROCESSING.md) |
| 3 | Climate signature | `04b_climate_signature_assam.py` | [05](05_PHASE_3_CLIMATE_SIGNATURE.md) |
| 4 | Climate regime clustering (Level A spatial, Level B seasonal) | `05_cluster_assam.py`, `cluster_lib.py`, `05a_level_b…`, `06_prepare_phase4_inputs_assam.py` | [06](06_PHASE_4_CLUSTERING.md) |
| 5 | PCM database and 8-constraint feasibility | `07_feasibility_filter.py` | [07](07_PHASE_5_FEASIBILITY.md) |
| 6 | MCDM (TOPSIS / GRA / PROMETHEE II / VIKOR + Borda / Copeland) and 5000-run Monte Carlo | `08_mcdm_ranking.py` | [08](08_PHASE_6_MCDM_MONTE_CARLO.md) |
| 7 | Physics validation, PCM-mass and supercooling sensitivity | `10_physics_validation.py`, `08_phase8_supercooling_sweep.py`, `physics_lib.py` | [09](09_PHASE_7_PHYSICS_VALIDATION.md) |
| 8 | Recommendation cards and seasonal sensitivity | `09_recommendation_cards.py`, `11_seasonal_pcm_sensitivity.py` | [10](10_PHASE_8_RECOMMENDATION_AND_SEASONAL.md) |
| — | Figures (Rajasthan set + Assam additions) | `PLOTSV2/*`, root plot scripts | [11](11_PLOTS_GUIDE.md) |
| — | Final results and limitations | — | [12](12_FINAL_RESULTS_AND_LIMITATIONS.md) |
| — | Reproducibility and every code change from the reference | `run_all_assam_v2.py` | [13](13_REPRODUCIBILITY_AND_CODE_CHANGES.md) |

## Headline results
- **4 climate regimes** (diagonal GMM on 34 standardized signature features, K chosen by the Rajasthan/Tamil Nadu rule): silhouette 0.297, bootstrap ARI 0.675 (20 Dec 2026 re-run), 10-seed stability 0.93 (28 Nov run, not recomputed); unchanged by the 2026-11-28 hour-alignment fix of `02_combine`.
  - C0 Southern Assam / Barak (21 points)
  - C1 Lower Brahmaputra valley (30)
  - C2 Central north-bank band (16)
  - C3 Upper Assam (13)
- **Shortlist:** savE OM49 (Tm 49 °C) and savE OM46 (47 °C) are in every cluster's Top-3. The third is RT50 (C0, C3), paraffin/EG (C1) or n-Tricosane (C2). OM49 is #1 in C0, C1 and C3; OM46 is #1 in C2.
- **Physics agreement:** legacy MCDM vs simulation Spearman ρ = 0.86 / 0.86 / 0.77 / 0.87 (p ≤ 9.8e-3); do not quote it. `common_simulation/outputs_v2/RESULTS.md`, design (a), gives ρ = +0.54 / +0.57 / +0.60 / +0.57 for C0–C3. The MCDM Top-1 loses 27.9 kWh/yr in C2 and 0.0 in C0, C1 and C3. No added value over Tm-only is shown. The simulator is not validated against an experiment.
- **Seasonal sensitivity:** the #1 PCM changes in 13 of 16 cluster × season cases, which motivates the adaptive control of O3.
- **Key caveats** (details in [12](12_FINAL_RESULTS_AND_LIMITATIONS.md)):
  - MCDM methods agree moderately (Kendall's W 0.66–0.69).
  - Entropy weighting is load-bearing (melting-point fitness gets 51–55 % of the weight).
  - In the lumped model, the 50 kg PCM tank does not beat a plain tank.
  - Noon ERA5-vs-POWER GHI correlation is 0.67 (sunrise / sunset 0.93 / 0.95 after the hour-alignment fix).
