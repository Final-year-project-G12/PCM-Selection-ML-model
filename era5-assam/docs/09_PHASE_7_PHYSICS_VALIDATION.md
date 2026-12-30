# 09 — Phase 7: Physics Validation

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Scripts:** `10_physics_validation.py`, `physics_lib.py` and `08_phase8_supercooling_sweep.py`. The Assam-corrected lumped model (bounded collector gain, 90 °C cutoff, UA tank loss) is inherited unchanged from the earlier Assam repository.

## Setup
- **Medoids:** ASP_0062, ASP_0005, ASP_0039 and ASP_0045, re-derived from the assignments and the signature.
- **Weather:** real NASA POWER hourly weather for 2025, fetched by `01c`.
- **Runs:** every feasible PCM in every cluster (49 runs), a full year each, with a provenance fingerprint check between Phases 5 and 6 (passed).

## Results
- **Calibration** (PCM RT47): solar fraction is 72.3 / 70.9 / 70.9 / 68.5 %. All 4 fall within the 54–84 % benchmark band (target about 69 %).
- **Agreement between MCDM consensus and simulated solar fraction (Spearman):**

| Cluster | ρ (Borda) | p | ρ (Copeland) | Verdict |
|---|---|---|---|---|
| 0 | 0.858 | 1.7e-4 | — | strong |
| 1 | 0.864 | 1.4e-4 | — | strong |
| 2 | 0.766 | 9.8e-3 | — | strong |
| 3 | 0.869 | 1.1e-4 | — | strong |
| 1 | 0.916 | 1.1e-5 | 0.906 | strong |
| 2 | 0.863 | 1.3e-3 | — | strong |
| 3 | 0.885 | 5.9e-5 | 0.892 | strong |

Part of the agreement comes from the shared melting-point criterion.

**Do not quote these legacy ρ values** (`10_physics_validation.py`). `common_simulation/outputs_v2/RESULTS.md`, design (a), gives ρ = +0.54 / +0.57 / +0.60 / +0.57 for C0–C3. The MCDM Top-1 loses 27.9 kWh/yr in C2 and 0.0 in C0, C1 and C3. No added value over Tm-only is shown. The simulator is not validated against an experiment. The C1 and C2 medoids (ASP_0005, ASP_0039) have identical NASA POWER hourly files for 2016–2025 (same source grid cell), so their simulations are not independent.

- **Solar fraction:** the simulated values are close together. In this legacy check the MCDM #1 ranks 3rd (C0), 1st (C1), 3rd (C2) and 2nd (C3).
- **PCM vs plain tank** (C0 medoid): 72.3 % vs 83.8 % (−13.7 %). The literature cites +4–30 %. This is a tank-dominated 50 kg configuration and the model's limitation; it is reported, not tuned.
- **PCM-mass sweep (50–800 kg):** the spread widens with mass, but the ranking of 5 representative candidates is not stable. Solar fraction is a weak discriminator at the default sizing (`pcm_mass_sensitivity_assam.csv`).
- **Supercooling sweep** (penalty k = 0, 0.1, 0.2, 0.3): ρ is identical at every k, and all medoids stay in band. Supercooling does not change any ranking in this model (`phase8_supercooling_sweep_assam.csv`).
- **Representative days** (`objective1/12_tank_temperature_melt_fraction.png`, simulation output):
  - The PCM melts fully between about 10:00 and 18:00 and discharges in the evening draw.
  - Tank water reaches 55–60 °C, above the 49.4 °C charging-ceiling heuristic. The heuristic is conservative relative to this model.
  - On a clear winter day in C3 (Upper Assam) the PCM only half-melts, so that cluster is charge-limited in winter.
  - Melt and solidification take about 1 hour, which is faster than the CFD cross-check found. The lumped capsule is a known limitation (a CFD cross-check in the earlier O2 work found slower melting).

**Outputs:** `physics_validation_assam.csv`, `spearman_rho_by_cluster_assam.csv`, `physics_validation_summary_assam.txt`, `phase8_supercooling_sweep_summary_assam.txt`.

**Figures:** `objective1/11_agreement_plot*`, `11b_physics_vs_mcdm_all_clusters.html`, `12_*`, `comparison/06`, `qc/qc_calibration_check.html`.
