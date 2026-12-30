> **2026-12-30:** PCM selection is now done by the uniform pipeline in `../o1_uniform/` (see its README). The ranking, recommendation and simulation results described below are the earlier per-state (legacy) ones.

# era5-assam — Assam Objective 1

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Objective 1.** Build a climate-region-aware recommendation framework. It clusters large-scale meteorological data and uses multi-criteria decision-making to pick the Top-2/Top-3 PCM candidates for each climatic regime.

This folder holds the single, verified version of Assam Objective 1, alongside `era5-rajasthan` and `era5-tamilnadu`. It uses the same Phase 2.5–4 implementation as Rajasthan and Tamil Nadu, with the Assam design basis. The folder was cleaned on 2026-11-28:
- **Old code and docs** are restorable from git commit `96edbca`.
- **Untracked old files** are in `M:/Final_year_pro/_archive_era5-assam_20261128/`.
- **Kept untouched:** the raw downloads in `data/raw/` (ERA5 NetCDF, NASA POWER JSON for all 80 points, the WorldPop raster, the boundary file) and the verified 80-point grid.

## Pipeline (what is Rajasthan/TN code, what is Assam)
| Stage | Script | Source |
|---|---|---|
| 80-point grid (fixed, verified input) | `00a_build_population_grid.py` → `data/processed/population_grid_points.csv` | Assam |
| Sun times | `00b_build_suntimes.py` | Rajasthan logic (pvlib SPA) |
| NASA POWER daily table (IST days) | `02b_build_daily_aggregates_assam.py` → `daily_aggregates_assam_src.csv` | Assam |
| ERA5 + NASA POWER sun-event table | `02_combine_assam.py` | Rajasthan logic + **hour-alignment fix** (ERA5 hour-ending vs POWER hour-starting labels; `docs/03`) |
| Tier-2 summary | `00_adapt_daily_to_rajasthan_format.py` | Rajasthan `build_summary()` (verbatim) |
| Cross-source agreement | `03b_agreement_analysis.py` | Rajasthan |
| Phase 2.5 preprocessing | `04_preprocess_assam.py` | Rajasthan (bounds, SZA night mask, per-season quantile mapping ERA5 → POWER, Hampel, hierarchical/MICE imputation); Assam IMD seasons |
| Phase 3 signature | `04b_climate_signature_assam.py` | Rajasthan (Tier 1, Tier 2, 5 interactions, PCA with 4 PCs) → 34 non-constant `*_z` features |
| Phase 4 clustering | `05_cluster_assam.py` + `cluster_lib.py`; Level B `05a` | Rajasthan/TN: diagonal GMM, K = 2..12, 50 bootstrap resamples, `suggest_k` (silhouette 0.15–0.35, expected range 2–4, highest bootstrap ARI), latitude relabelling |
| Phase 4 design basis | `06_prepare_phase4_inputs_assam.py` | Assam: 50 °C delivery, 6 K approach (Tm target 56 °C), 300 L/day, 50 kg PCM, SHARE_PCM 0.5, T_mains = max(5, Ta − 6) |
| Phase 5 feasibility | `07_feasibility_filter.py` (+ `07b` mains-rule sensitivity) | Rajasthan engine, Assam capped-anchor window, calibrated κ |
| Phase 6 MCDM | `08_mcdm_ranking.py` | TOPSIS / GRA / PROMETHEE II / VIKOR + Borda / Copeland, 5000-run Monte Carlo |
| Phase 7 physics | `10_physics_validation.py`, `08_phase8_supercooling_sweep.py`, `physics_lib.py` | Assam-corrected lumped model, medoid NASA POWER weather |
| Phase 8 | `09_recommendation_cards.py`, `11_seasonal_pcm_sensitivity.py` | Rajasthan engines; Assam mains rule and seasons |

Every change to ported code is listed in `docs/13_REPRODUCIBILITY_AND_CODE_CHANGES.md` and marked `O1-v2` in the source.

## Results

### Climate regimes (K=4, population-weighted profiles)
| Cluster | Points | Population (M) | Location (mean lat/lon) | Ta (°C) | GHI (kWh/m²/day) | kt | Cloudy days | Sunrise RH (%) | L_required (kJ/kg) | Medoid |
|---|---|---|---|---|---|---|---|---|---|---|
| 0: Southern Assam / Barak and hills, sunniest, largest DTR | 21 | 7.6 | 25.8 N, 93.4 E | 25.7 | 4.43 | 0.772 | 2.6 % | 91.1 | 381 | ASP_0062 |
| 1: Lower / western Brahmaputra valley, warmest, windiest | 30 | 14.5 | 26.2 N, 91.4 E | 26.0 | 4.26 | 0.773 | 2.8 % | 89.5 | 376 | ASP_0005 |
| 2: Central north-bank band, coolest, driest mornings | 16 | 4.7 | 26.7 N, 92.0 E | 23.7 | 4.28 | 0.771 | 2.7 % | 85.8 | 406 | ASP_0039 |
| 3: Upper Assam, cloudiest, lowest solar resource | 13 | 4.0 | 27.3 N, 94.9 E | 24.7 | 3.96 | 0.696 | 7.0 % | 91.6 | 393 | ASP_0045 |

- **Charging ceiling** (Tm_target_capped_C): 49.4–49.8 °C in every cluster.
- **K selection:** K=4 by the Rajasthan / Tamil Nadu rule (silhouette 0.297, bootstrap ARI 0.675; 10-seed stability 0.93 is from the 28 Nov run and was not recomputed after the 20 Dec re-run). Uttarakhand's criteria also give K=4.

### PCM recommendation
| Cluster | Feasible PCMs (κ = 0.4) | Consensus Top-3 | Monte-Carlo Top-3 % | Physics solar-fraction rank of Top-3 |
|---|---|---|---|---|
| 0 | 13 | savE OM49, savE OM46, RT50 | 27.5 / 65.6 / 77.8 | 3 / 5 / 4 |
| 1 | 13 | savE OM49, savE OM46, Paraffin/EG | 36.3 / 60.7 / 68.2 | 1 / 3 / 4 |
| 2 | 10 | savE OM46, savE OM49, n-Tricosane | 86.8 / 58.0 / 45.0 | 3 / 1 / 2 |
| 3 | 13 | savE OM49, savE OM46, RT50 | 26.4 / 65.3 / 77.3 | 2 / 3 / 4 |
- **Shortlist:** savE OM49 (Tm 49 °C) and savE OM46 (47 °C) take the first two places in every cluster. The third is RT50 (C0, C3), the paraffin / expanded-graphite composite (C1) or n-Tricosane (C2). RT50 is the most Monte-Carlo-robust candidate in clusters 0, 1 and 3 (about 77–78 % Top-3); OM46 is in cluster 2 (87 %).
- **MCDM method agreement is moderate:** Kendall's W = 0.66–0.69. GRA now includes column normalisation (`gra()` in `08_mcdm_ranking.py`, corrected 2026-12-30), and all Assam results here were rerun with it. Rajasthan and Tamil Nadu have not been corrected.
- **Physics check:** all 4 medoids are calibrated in band (solar fraction 68.5–72.3 %). The legacy Spearman ρ between the MCDM consensus and simulated solar fraction is 0.86 / 0.86 / 0.77 / 0.87 (p ≤ 9.8e-3). Part of the agreement comes from the shared melting-point criterion.
- **Do not quote the legacy ρ** (`10_physics_validation.py`). `common_simulation/outputs_v2/RESULTS.md`, design (a), gives ρ = +0.54 / +0.57 / +0.60 / +0.57 for C0–C3. The MCDM Top-1 loses 27.9 kWh/yr in C2 and 0.0 in C0, C1 and C3. No added value over Tm-only is shown. The simulator is not validated against an experiment.
- The C1 and C2 medoids (ASP_0005, ASP_0039) have identical NASA POWER hourly files for 2016–2025 (same source grid cell), so their simulations are not independent.
- **Seasonal sensitivity** (4 IMD seasons): in 13 of 16 cluster × season cases, the #1 PCM differs from the annual pick.
  - Winter needs 450–481 kJ/kg and favours OM49.
  - Pre-Monsoon, Monsoon and Post-Monsoon favour the paraffin / expanded-graphite composite (OM49 in C2).
  - This motivates the adaptive controller (O3).
- **Supercooling sweep** (penalty k = 0–0.3): ρ is unchanged; supercooling does not alter any ranking in this model.
- **Level B** (seasonal regimes): K=8. It mostly re-discovers the four seasons (season ARI 0.69).
- **ERA5 vs NASA POWER GHI** (hour-aligned): r = 0.93 at sunrise and 0.95 at sunset. At noon r = 0.67, which flags MANUAL_REVIEW under Rajasthan's rule; this is mitigated by per-season quantile mapping and by POWER-based daily indices.

### Caveats
- GMM membership probabilities saturate at about 1.0 for all 80 points, so use the hard labels.
- GRA now includes column normalisation (`gra()` in `08_mcdm_ranking.py`, corrected 2026-12-30), and all Assam results here were rerun with it. Rajasthan and Tamil Nadu have not been corrected.
- Köppen–Geiger check (`05e_koppen_validation_assam.py`): ARI = 0.00, NMI = 0.19. The regimes do not match the Köppen classes.
- `monsoon_index` is a GHI-fraction proxy (no NASA POWER precipitation downloaded).
- In the lumped physics model, the 50 kg PCM tank does not beat a plain tank (−13.7 %; legacy comparator). The 2026-12-23 cross-check (equal total volume) finds the PCM tank beats water for Assam in all four designs.
- Entropy weighting is load-bearing. With literature-prior weights only, the Top-3 is savE OM49, savE OM46 and n-Docosane in C0, C1 and C3, and savE OM49, n-Docosane and RT45HC in C2.

## Documentation and figures
- `docs/00`–`13`:
  - master overview, project context, data sources;
  - one document per phase (1–8);
  - plots guide, final results and limitations, reproducibility and code changes.
- Figures: about 160 files under `data/plots/` and `PLOTSV2/verify_*` (the full Rajasthan figure set; see `docs/11_PLOTS_GUIDE.md`), plus the curated 6-phase presentation set in `PLOTSV2/Plots/` and `data/plots/ppt/`.

## Reproduce
Use `/c/Python314/python`:
```
python run_all_assam_v2.py            # all pipeline stages (from data/raw) + 20 figure scripts
python run_all_assam_v2.py pipeline   # pipeline only
python run_all_assam_v2.py plots      # figures only
```
- Per-stage logs go to `outputs/plotlogs/`.
- Total time is about 45 minutes (the `02_combine` step about 13 minutes, MCDM about 11).
- Nothing is downloaded: all raw data is in `data/raw/`.
