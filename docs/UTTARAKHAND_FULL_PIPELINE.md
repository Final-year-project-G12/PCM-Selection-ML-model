# Uttarakhand ERA5 → PCM Selection Pipeline

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Uttarakhand current results](../docs/uttarakhand/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline. Uttarakhand's features and regimes were also rebuilt.
<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

## Consolidated Phase 1–8 Audit Documentation & Readiness Assessment

This document consolidates the complete, verified Uttarakhand audit documentation set across all pipeline phases (Phases 1 through 8), post-hoc verification, literature mapping, and final readiness evaluation.

---

## Included Source Files

1. `00_MASTER_OVERVIEW.md`
2. `01_PROJECT_CONTEXT.md`
3. `02_DATA_SOURCES_AND_VARIABLES.md`
4. `03_PHASE_1_AUDIT.md`
5. `04_PHASE_2_AUDIT.md`
6. `05_PHASE_3_AUDIT.md`
7. `06_PHASE_4_AUDIT.md`
8. `07_PHASE_5_AUDIT.md`
9. `08_PHASE_6_AUDIT.md`
10. `09_PHASE_7_AUDIT.md`
11. `10_PHASE_8_AUDIT.md`
12. `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`
13. `12_FINAL_READINESS_REPORT.md`
14. `13_LITERATURE_MAPPING.md`
15. `CONSOLIDATION_SUMMARY.md`

---

---

---

---

# Source File 0: 00_MASTER_OVERVIEW.md
Source: `docs/uttarakhand/00_MASTER_OVERVIEW.md`

# 00 — Master Overview: ERA5 Uttarakhand Climate → PCM Selection Pipeline

> **Fixed (2026-12-24):** `09b_monte_carlo_stability.py` added extra noise to `f_Tm`. It is fixed and re-run; Uttarakhand Monte Carlo figures quoted below from the old run are wrong. Use `era5-uttarakhand/data/processed/pcm/monte_carlo_stability.csv`: the nominal Top-1 is in the Top-3 in 24-29% of draws (regimes 0-2) and 23% (regime 3); RT57HC and n-Hexacosane (C26) are the most stable (56-58%).

> **Superseded (2026-12-23):** Spearman rho, solar-fraction and benchmark-band figures from `10_physics_validation.py` are a legacy rank check. Current cross-check: `common_simulation/outputs_v2/RESULTS.md` (simulator unvalidated).

## Corrections applied 2026-11-10

Source: `.claude/Objective_1_and_Objective_2_corrected_methodology_.docx`, each item checked against the file named. **Documentation and comments only:** no pipeline was re-run and no file under `data/`, `outputs/` or `results/` changed. (The later 2026-11 K = 4 merge did re-run the O1 pipeline; see the K section below.) Code edits were comments only (the delivery-basis notes in `04b_climate_signature.py`, `10_physics_validation.py`, `11_level_b_seasonal_analysis.py` and the K note in `05_cluster_uttarakhand.py`).

### Delivery and melting-target basis (versioned table, v2026-11-10)

| State | O1 delivery basis | O1 Tm target (nominal) | Capped targets actually used for ranking | O2 delivery target | PCM limit |
|---|---|---|---|---|---|
| Uttarakhand | 50 C, own constants (`era5-uttarakhand/04b_climate_signature.py:66`, `10_physics_validation.py:245`, `11_level_b_seasonal_analysis.py:76`); NOT imported from `pcm_shared_config.py`, which says 60 C | 57 C (`04b_climate_signature.py:68`, 50 + 7) | K = 4 (O1 main since the 2026-11 merge, and the O2 input): 57.00 / 57.00 / 56.51 / 55.16 for clusters 0-3 (`Tm_target_C_regime_capped`, `data/processed/clustering/cluster_profiles_uttarakhand.csv`; same values in `OBJECTIVE2/Objective---2/objective2-uttarakhand/data/objective1/mcdm_topk_by_cluster.csv`) | 50 C (`OBJECTIVE2/Objective---2/objective2-uttarakhand/configs/system_config_shared.yaml:84`, comment there: "matches Obj1's T_DELIVERY_C") | 65 C (same file, line 55) |

Two different things are called "delivery". For Uttarakhand the two meanings coincide numerically (50 C in O1 sizing and in O2), but this is **not** the Rajasthan / Tamil Nadu basis: there O1 sizes at 60 C (Avargani 2021 capability validated at 60 +/- 2 C, `pcm_shared_config.py:36-50`) and O2 counts hot water as delivered above 45 C. **Decided (2026-11, open decision b closed): Uttarakhand keeps the 50 C delivery basis** (O1 `Tm_target` = 50 + 7 = 57 C, O2 delivery target 50 C); it is not moved to the 60 C Rajasthan / Tamil Nadu basis, which would have required a full O1 and O2 re-run. Because 57 C is below the 65 C PCM limit, no nominal target here exceeds the limit; O2's held-out PCM peaks were 62.0-64.2 C (`results/g10_heldout_results.csv`).

### K = 5 versus K = 4 - RECONCILED (2026-11): O1 main now uses K = 4, matching O2

This section used to record that `05_cluster_uttarakhand.py` on main had `K_FINAL = 5` while O2
Uttarakhand was built from K = 4 outputs (O1 commit `6be0dcd`, then only on `origin/tamilnadu-data`).
That commit has now been merged into main: `K_FINAL = 4`, and the O1 pipeline and plots were re-run so
the outputs on disk have four clusters (10 / 23 / 9 / 3 points), the same four regimes O2 consumed
(`OBJECTIVE2/Objective---2/objective2-uttarakhand/data/objective1/cluster_profiles_uttarakhand.csv`).
Reason for K = 4 (`06_PHASE_4_AUDIT.md`, "Choice of K"): best silhouette (0.362) and
Calinski-Harabasz (28.7) of K = 2..10, second-best Davies-Bouldin (0.939), and the most stable partition
(subsample ARI 0.90 against 0.68 at K = 5). K = 3 was checked explicitly and is K = 4 with Clusters 0 and 1
merged. The O1 results below are the K = 4 results.

### What changed

- **Physics wording.** "Physics-validated ranking" replaced (Phase 7 row below, `12_FINAL_READINESS_REPORT.md`). Replacement: The MCDM ranking was compared with the project's lumped-enthalpy physics model; agreement was weak and not statistically significant, so predictive validity was not established. Uttarakhand (K = 4 outputs): Spearman rho by cluster 0-3 = +0.105 / -0.140 / -0.338 / -0.168, n = 20 per cluster, all p >= 0.14 (`era5-uttarakhand/data/processed/pcm/physics_validation_spearman.csv`). (The K = 5 run gave +0.023 / -0.168 / -0.338 / +0.169 / -0.140; an earlier range "-0.227 to +0.171" did not match the file and was corrected.)
- **Weights.** "Entropy weights blended with the stated priors, with a capped supercooling weight". `08_mcdm_ranking.py:270-272` blends entropy with `AHP_PRIOR` at lambda = 0.5; no pairwise elicitation was performed, so never "AHP-weighted" or "AHP-elicited".
- **Population.** "Population-weighted point selection and cluster profiles", never "population-weighted clustering": `sample_weight` appears nowhere in `05_cluster_uttarakhand.py`; profiles use `np.average(..., weights=population)` (`06_PHASE_4_AUDIT.md`).
- **MCDM agreement.** Kendall W (0.782-0.842 in the K = 4 run; 0.708-0.842 in the earlier K = 5 run) is internal robustness across methods, not evidence that a PCM performs best.
- **Clustering caveats kept.** BIC picks a density model, not necessarily a meaningful number of climate regimes (Baudry et al. 2010); GMM suits overlapping signatures (Baldo and Locatelli 2022); the clustering method changes the recovered regimes (Babanov, Semenov and Mokhov 2023; author list as in `.claude/Sources/references.bib`).
- **External validation.** None for Uttarakhand: no Koppen-Geiger or NBC/ECBC comparison exists. The K = 4 choice was checked once by hand with a subsample ARI (mean 0.90), but no bootstrap stability script or output is committed (no such files under `era5-uttarakhand/data/processed/`).

### Already correct (verified, no edit)

Diagonal covariance (`05_cluster_uttarakhand.py:114,163`); the AHP placeholder was already labelled "an honest placeholder, not a claimed AHP result" (`08_PHASE_6_AUDIT.md`); `09_PHASE_7_AUDIT.md` already lists the correct rho and p values (-0.338 p = 0.144; +0.169 p = 0.477); the master overview already said Koppen / NBC-ECBC and bootstrap stability are missing.

### Still open

~~K = 4 versus K = 5 reconciliation (open decision a)~~ resolved 2026-11 (K = 4, see above); ~~whether Uttarakhand adopts the 60 C O1 basis (open decision b)~~ decided 2026-11: it keeps 50 C; NBC/ECBC and Koppen not wired in; no AHP elicitation.

---

## Project objective

Final-year B.Tech CSE project (Group 12, Amrita School of Engineering, Guide: Dr. T. Deepika):
**"Climate-Adaptive Intelligent Control and Optimization of PCM Thermal Storage for Solar Water
Heating."** Objective 1 (the scope of this audit) builds a **climate-region-aware PCM
recommendation framework**: turn 10 years of reanalysis climate data (at population-weighted sampling points) into
climate regimes, derive PCM performance targets per regime, and rank candidate phase-change
materials against those targets.

Governing document referenced throughout the Uttarakhand source code: the "Objective 1 plan",
cited in-script as **v3.0** (with `05_cluster_regions.py` still citing v2.0). Every script
docstring in `era5-uttarakhand/` names its plan section — §4.3 (Repair 1), §5 (preprocessing),
§6 / §6.2 / §6.3 (signature), §7 (clustering), §8 + Table 12 (feasibility), §9 / §9.2 / §9.5 /
Table 13 (MCDM), §11 + Table 18 (recommendation cards), Table 16 (solar-fraction benchmark).

**Scope decision recorded in the source files** (`NEXT_STEPS.md`, `README_PREPROCESSING.md`,
`05_cluster_uttarakhand.py`): *finish Objective 1 on Uttarakhand alone.* Cross-state clustering is
documented as future work and is deliberately not run. `05_cluster_regions.py` is present but
inert.

## What the ERA5 Uttarakhand pipeline does

Per `README.md`, the pipeline "builds a solar/climate dataset for Uttarakhand, sampled at
**population-weighted locations** and **astronomically computed sun-event times** (sunrise, solar
noon, sunset) rather than a uniform grid on fixed clock hours."

1. Samples Uttarakhand at **45 population-weighted points** on ERA5's own 0.25° grid, keeping the
   minimal set of highest-population cells covering >= 87.5 % of the state's raster population
   (`00a_build_population_grid.py`, `COVERAGE_TARGET = 0.875`), then attaches each point's real
   per-point elevation (196 m–2510 m across the 45 points) from ERA5's time-invariant geopotential
   field (`00c_attach_elevation.py`, added to fix a flat 1200 m elevation assumption — see below).
2. Pulls **ERA5 reanalysis** and **NASA POWER** for the *same* points and the *same* sun-event
   instants, keeping both as `era5_*` / `power_*` columns so one can be cross-checked against the
   other.
3. Repairs the 3-rows-per-day sampling limitation by re-reading the **full NASA POWER hourly
   cache** already on disk to build true daily integrals (`02b_build_daily_aggregates.py`,
   "Phase 2 Repair 1").
4. Reduces 10 years × 3 sun-events/day per point into a **two-tier ~18-index climate signature**
   (Tier 1 sun-event proxies + Tier 2 true daily integrals), plus 4 interaction terms and a PCA of
   the correlated temperature/elevation block (`04b_climate_signature.py`).
5. Clusters the 45 points into climate regimes with a **Gaussian Mixture Model, diagonal
   covariance, K = 4** (`05_cluster_uttarakhand.py`; re-chosen from 5 in 2026-10, and since 2026-12
   picked automatically by a rank-sum vote over silhouette / DB / CH — see `06_PHASE_4_AUDIT.md`
   "Choice of K").
6. Screens a **55-row PCM property database** against each regime's `Tm_target` / `L_required`
   (`06_build_pcm_database.py`, `07_feasibility_filter.py`, with `07b_charging_feasibility.py`'s
   regime-dependent Tm cap now materially lowering the target for 2 of the 4 clusters), then ranks
   survivors with a **four-method MCDM stack (TOPSIS + GRA + PROMETHEE II + VIKOR)**,
   entropy weights blended with the stated priors (no AHP elicitation), a Gaussian Tm-fitness transform, and a **Borda consensus with
   Kendall's W** (`08_mcdm_ranking.py`).
7. Stress-tests the ranking with a **Monte Carlo** over weight/property perturbations (2,000
   draws/cluster by default, 5,000 with `--draws 5000`)
   (`09b_monte_carlo_stability.py`) and validates it against a **grey-box lumped-enthalpy PCM tank
   physics simulation** (`10_physics_validation.py`), then aggregates the result into one markdown
   recommendation card per regime (`09_recommendation_cards.py`).

## Complete pipeline map (as actually implemented in `era5-uttarakhand/`)

```
PHASE 0/1 — SAMPLING DESIGN + RAW DOWNLOAD
  00a_build_population_grid.py    -> data/processed/population_grid_points.csv   (45 pts, >=87.5% pop)
  00b_build_suntimes.py           -> data/processed/suntimes.csv                 (pvlib SPA, UTC)
  00c_attach_elevation.py         -> data/processed/population_grid_points.csv   (adds real elevation_m,
                                     196m-2510m, from ERA5 geopotential; fixes the old flat 1200m default)
  01_download_era5_uttarakhand.py -> data/raw/era5/points/era5_UK_points_{yyyy}_{mm}_{instant,accum}.nc
  01b_download_nasapower.py       -> data/raw/nasapower/power_{point_id}_{year}.json
  00_unzip_accum.py               -> (fixes CDS zip-disguised-as-.nc files in place)
        |
PHASE 2 — COMBINE + DAILY-INTEGRAL REPAIR
  02_combine_uttarakhand.py       -> data/processed/climate_uttarakhand_points.csv
                                     (uses each point's real elevation_m for solar geometry, falling
                                     back to DEFAULT_ALT_M=1200 only if elevation_m is missing;
                                     deaccumulate() fixed to return ERA5's per-step value directly —
                                     see "What remains" below)
  02b_build_daily_aggregates.py   -> data/processed/daily_aggregates_uttarakhand.csv
                                     data/processed/tier2_signature_uttarakhand.csv
        |
PHASE 2 QA — RAW CHECKS (read-only, before cleaning)
  03_plots_raw.py                 -> data/plots/raw/*.png  + C_era5_vs_power_stats.csv
  03b_interactive_raw_qa.py       -> data/plots/raw_interactive/*.html
  03b_agreement_analysis.py       -> outputs/bias_decision_uttarakhand.txt (per-season quantile-mapping
                                     bias decision; GHI noon MBE=+19.55 W/m^2, r=0.759, branch
                                     QUANTILE_MAP, post deaccumulation fix)
        |
PHASE 2 — PREPROCESSING & QUALITY CONTROL (13 steps)
  04_preprocess_uttarakhand.py    -> data/preprocessed/uttarakhand_cleaned_physical.csv
                                     data/preprocessed/uttarakhand_cleaned_scaled.csv
                                     scalers.pkl, qc_report.txt, correlation_*.csv,
                                     vif_report.csv, yeo_johnson_skew.csv, *.png
        |
PHASE 2 QA — POST-CLEANING CHECKS
  04c_postprocess_plots.py            -> data/plots/post_preprocess/*.png + C_qc_flag_counts.csv
  04c_interactive_postprocess_qc.py   -> data/plots/post_preprocess_interactive/*.html
        |
PHASE 3 — CLIMATE SIGNATURE (Tier 1 sun-event + Tier 2 true daily integral)
  04b_climate_signature.py        -> data/processed/signatures/climate_signature_uttarakhand.csv
                                     pca_loadings.csv; 3 diagnostic PNGs -> data/plots/signatures/
  04d_signature_interactive.py    -> data/plots/signatures/interactive/*.html
        |
PHASE 4 — CLIMATE REGIME CLUSTERING (Uttarakhand only)
  05_cluster_uttarakhand.py       -> data/processed/clustering/bic_selection_uttarakhand.csv
                                     kmeans_comparison_uttarakhand.csv
                                     cluster_assignments_uttarakhand.csv (soft membership)
                                     cluster_profiles_uttarakhand.csv    (population-weighted)
                                     data/plots/clustering/cluster_map.png   (K = 4)
  05b_cluster_interactive.py      -> data/plots/clustering/interactive/*.html
        |
PHASE 4 — OPTIONAL EXPLORATION
  05c_explore_interactive.py      -> Streamlit app (raw / processed / comparison)
  05d_plots_comprehensive.py      -> data/plots/comprehensive/{maps,timeseries,statistics,solar_resource}
        |
PHASE 5 — PCM DATABASE + FEASIBILITY FILTERING
  PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv           (55-row input, committed)
  06_build_pcm_database.py        -> data/processed/pcm/pcm_database_uttarakhand.csv
  07b_charging_feasibility.py     -> adds Tm_target_C_regime_capped to cluster profiles — a real
                                     regime-dependent cap for Clusters 2 (56.51C) and 3 (55.16C) after
                                     the poor_day_kt normalization bug was fixed (was a near no-op before)
  07_feasibility_filter.py        -> data/processed/pcm/feasibility_survivors_by_cluster.csv
        |
PHASE 6 — MULTI-CRITERIA RANKING (TOPSIS + GRA + PROMETHEE II + VIKOR)
  08_mcdm_ranking.py              -> data/processed/pcm/mcdm_topk_by_cluster.csv
                                     data/processed/pcm/mcdm_full_scores_by_cluster.csv
  09b_monte_carlo_stability.py    -> data/processed/pcm/monte_carlo_stability.csv, 2,000 draws default
                                     (Top-3-inclusion / Top-1-retention probability per candidate per cluster)
  11_level_b_seasonal_analysis.py -> data/processed/pcm/level_b_seasonal_topk.csv (runs after 08)
        |
PHASE 7 — PHYSICS-BASED VALIDATION
  10_physics_validation.py        -> data/processed/pcm/physics_validation_results.csv
                                     data/processed/pcm/physics_validation_spearman.csv
        |
PHASE 8 — RECOMMENDATION CARDS
  09_recommendation_cards.py      -> data/processed/pcm/recommendation_cards.md

FIGURE / VERIFICATION LAYER (not part of the numbered phase chain)
  generate_objective1_plots.py    -> data/plots/objective1/*               (13-plot set, docs/PLOT_NAMING.md)
  comparison_plots_uttarakhand.py -> data/plots/comparison/*               (path bug fixed 2026-09; produced)
  verify_01_preprocessing.py      -> data/plots/verify_preprocessing/*
  verify_02_clustering.py         -> data/plots/verify_clustering/*
  verify_03_feasibility.py        -> data/plots/verify_feasibility/*
  verify_04_ranking.py            -> data/plots/verify_ranking/*
```

## Phase 1–8 status at a glance

| Phase | Script(s) | Status | Headline finding (Uttarakhand) |
|---|---|---|---|
| 1 — Data Collection | `00a`, `00b`, `00c`, `01`, `01b`, `00_unzip_accum` | **RUN** (evidenced by downstream artefacts) | 45 points `UKP_0001–UKP_0045`, 10,475,711 population covered, 2016–2025; `00c_attach_elevation.py` attaches real per-point elevation (196m–2510m) |
| 2 — Combine + Tier-2 repair | `02`, `02b` | **RUN** | `climate_uttarakhand_points.csv` = **493,155 rows** = 45 × 3653 × 3 exactly (no rows lost to the 3 h match window); `deaccumulate()` fixed to return ERA5's per-step value directly (was deflating GHI ~10x) |
| 2 QA — Raw checks | `03`, `03b`, `03b_agreement_analysis` | **RUN** | Noon peaks GHI (timezone check passes); post-fix ERA5-vs-POWER GHI cross-source agreement: **MBE = +19.6 W/m², r = 0.759**, decision branch **QUANTILE_MAP** (before the deaccumulation fix this was MBE = −602 W/m², r = −0.03, branch MANUAL_REVIEW) |
| 2 — Preprocessing & QC | `04`, `04c` ×2 | **RUN** | 493,155 -> **489,105 rows** (99.2 % retention); 37 -> 90 columns; 0 residual NaN; `qc_report.txt` 5/5 checks PASS |
| 3 — Climate Signature | `04b`, `04d` | **RUN** | `Tm_target` fixed at **57 °C** for every point (50 + 7, indirect-system rule); PCA temperature/elevation block now uses real `elevation_m` (balanced ~0.37 loading on PC1, which explains 90.7% of variance) instead of the old pressure-derived `elev_proxy` (which had an outsized, unexplained −0.33/0.59 loading) |
| 4 — Regime Clustering | `05`, `05b` | **RUN** | **K = 4**, chosen automatically since 2026-12 (was 5 until 2026-10), GMM **diagonal** covariance; sizes **10 / 23 / 9 / 3** (Clusters 0–3); silhouette **0.362**, DB 0.939, CH 28.7 — best silhouette/CH of K = 2…10 and most stable; regimes ordered by temperature/elevation (~24.7 °C / 320 m → ~13.8 °C / 2,220 m) |
| 5 — Feasibility Filtering | `06`, `07` (`07b`) | **RUN** | 55-candidate database; melting window [52, 65] °C; **29/29/29/30 candidates survive in Clusters 0–3** — `07b`'s regime cap lowers `Tm_target` for Clusters 2 (56.51 °C) and 3 (55.16 °C), but only Cluster 3's survivor set changes |
| 6 — MCDM Ranking | `08` | **RUN** | Four-method stack — TOPSIS + GRA + PROMETHEE II + VIKOR + Borda consensus; Top-1 is **PureTemp 58** in Clusters 0/1/2 (Clusters 0 and 1 rank identically; Cluster 2 has a VIKOR compromise set) and **PureTemp 53** in Cluster 3 (high Himalaya); Kendall's W ranges 0.782–0.842 per cluster |
| 6b — Monte Carlo Stability | `09b_monte_carlo_stability.py` | **RUN** | 2,000 draws/cluster; `n-Octacosane (C28)` has the highest Top-3-inclusion probability in every cluster (36.4%–39.3%); best Top-1 retention 16.3%–18.6% — lower than other states because Uttarakhand's feasible pool (29–30 candidates/cluster) is much larger and more homogeneous |
| 7 — Physics Validation | `10_physics_validation.py` | **RUN** | Grey-box lumped-enthalpy tank model (backward-Euler); after fixing a spurious term in the tank-temperature solve and a one-directional `Qp` latent-heat accumulator, **0% of simulations land in the published 54–84% solar-fraction benchmark band** (actual ~12–20% across the 4 clusters) — the previously-reported 92%-in-band figure was an artifact of those two bugs and is not valid. Per-cluster Spearman rho (consensus rank vs. simulated solar fraction), from `physics_validation_spearman.csv` (n = 20 per cluster): Cluster 0 = +0.105, Cluster 1 = −0.140, Cluster 2 = −0.338, Cluster 3 = −0.168 — all p >= 0.14, none significant. The high-elevation Cluster 3 never meets the delivery target (0 h/yr) |
| 8 — Recommendation Cards | `09` | **RUN, OUTPUT NOT COMMITTED** | `recommendation_cards.md` exists on disk (regenerated against the current, corrected Phase 5–7 results) but `data/processed/` remains git-ignored, so it is not present in this repository |

## Current architecture

- **Language/stack**: Python, pandas/numpy/scikit-learn/scipy/statsmodels, `pvlib` for solar
  geometry and sun times, `cdsapi` for ERA5, `xarray`/`netCDF4` for NetCDF,
  matplotlib/seaborn/plotly/folium/branca for figures, `streamlit` for `05c`.
- **Path convention**: every numbered script imports `config.py`, which anchors all paths to
  `era5-uttarakhand/` regardless of the working directory. The four `verify_*.py` scripts and
  `generate_objective1_plots.py` do **not** use `config.py` (see `12_FINAL_READINESS_REPORT.md`).
- **Resumability**: `00a`, `00b`, `01`, `01b` are all resumable/skip-if-done. Everything from
  `02b` onward overwrites its outputs fresh — stated explicitly in `README.md`.
- **Hard gates**: `04b` refuses to run without `tier2_signature_uttarakhand.csv`; `04` step 13 is
  a PASS/FAIL validation gate; `09` exits early if any of its four inputs is missing.
- **State-parameterisation**: `05_cluster_regions.py` is written state-agnostically and its
  `REGION_FILES` dict already points at Uttarakhand + a Rajasthan placeholder, but it returns
  early unless >= 2 region signature files exist.

## Uttarakhand-specific design choices recorded in the source

| Choice | Value in `era5-uttarakhand/` | Where stated |
|---|---|---|
| Sampling points | 45 | `00a` output; `NEXT_STEPS.md`; `README_PREPROCESSING.md` |
| Point-ID prefix | `UKP_####` | `00a_build_population_grid.py` line 259 |
| Per-point elevation | Real elevation from ERA5 geopotential, **196 m – 2510 m** across the 45 points (`00c_attach_elevation.py`); `DEFAULT_ALT_M = 1200` in `02_combine_uttarakhand.py` survives only as a fallback if `elevation_m` is missing for a point | `00c_attach_elevation.py`; `02_combine_uttarakhand.py` |
| Season map | Winter DJF / **Summer MAM** / **Monsoon JJA** / **Retreat SON** | `02_combine_uttarakhand.py` `SEASON_MAP` |
| Accumulated-field handling | `deaccumulate()` — now a pass-through returning ERA5's per-step (already-hourly) value directly; the old `diff()`-against-prior-hour logic assumed a since-reset accumulation convention ERA5 does not actually use here, and was deflating GHI ~10x | `02_combine_uttarakhand.py` |
| `Tm_target` | Constant **57 °C** (`T_DELIVERY_C = 50` + `DT_APPROACH_C = 7`) for every point; regime-capped downward for Clusters 2 (56.51 °C) and 3 (55.16 °C) by `07b_charging_feasibility.py` | `04b_climate_signature.py`; `07b_charging_feasibility.py` |
| GMM covariance | **`diag`** (diagonal) — deliberately not `full`, to avoid overfitting a high-dimensional covariance with only 45 samples | `05_cluster_uttarakhand.py` |
| K | **4**, automatic rank-sum vote since 2026-12 (was 5 until 2026-10); override with `K_OVERRIDE` / `--k` | `05_cluster_uttarakhand.py` |
| Silhouette accept band | 0.15 – 0.40 (widened from the 4-state 0.15 – 0.35); the actual run scores **0.362** | `05_cluster_uttarakhand.py` |
| PCM database size | **55 rows** (31 manufacturer + 24 literature) | `06_build_pcm_database.py`; verified against the CSV |
| MCDM methods | **TOPSIS + GRA + PROMETHEE II + VIKOR** (four methods) | `08_mcdm_ranking.py` |
| Monte Carlo draws | **Implemented** — 2,000 draws/cluster by default, `--draws 5000` for the full spec (Dirichlet-perturbed weights + property jitter) | `09b_monte_carlo_stability.py` |
| Physics validation | **Implemented** — backward-Euler grey-box lumped-enthalpy PCM tank model | `10_physics_validation.py` |

## Main datasets produced

Only the plot tree and the PCM property CSVs are committed. `data/raw/`, `data/processed/` and
`data/preprocessed/` are all listed in `era5-uttarakhand/.gitignore`, so the CSVs below exist on
the author's machine but **are not present in this repository**. Row counts marked *(observed)*
were recovered from committed plot artefacts; those marked *(expected)* are arithmetic from the
scripts' own constants.

| File | Rows | Grain | Produced by | Basis |
|---|---|---|---|---|
| `population_grid_points.csv` | 45 | 1 row/point | `00a` | observed (45 markers, 45 popups) |
| `suntimes.csv` | 493,155 | 1 row/point/date/event | `00b` | expected (45 × 3653 × 3) |
| `climate_uttarakhand_points.csv` | **493,155** | 1 row/point/date/event | `02` | observed (`C_era5_vs_power_stats.csv` n; verify summary) |
| `daily_aggregates_uttarakhand.csv` | <= 164,385 | 1 row/point/day | `02b` | expected (45 × 3653, minus days with < 20 h POWER coverage) |
| `tier2_signature_uttarakhand.csv` | <= 45 | 1 row/point | `02b` | expected |
| `uttarakhand_cleaned_physical.csv` | **489,105** × 89 cols | 1 row/point/date/event | `04` | observed (verify summary) |
| `uttarakhand_cleaned_scaled.csv` | 489,105 | same rows, MinMax-scaled | `04` | expected |
| `climate_signature_uttarakhand.csv` | 45 | 1 row/point | `04b` | expected |
| `cluster_assignments_uttarakhand.csv` | 45 | 1 row/point | `05` | observed (folium popups) |
| `cluster_profiles_uttarakhand.csv` | 4 | 1 row/cluster | `05` | observed; sizes 10/23/9/3 for Clusters 0–3 |
| `pcm_database_uttarakhand.csv` | 55 | 1 row/PCM | `06` | observed (source CSV + plot counts) |
| `feasibility_survivors_by_cluster.csv` | **220** (55 × 4, all rows kept with `passes_all` flag) | 1 row/cluster × PCM | `07` | observed (verify summary); survivor counts per cluster 29/29/29/30 |
| `mcdm_topk_by_cluster.csv` | **12** (4 clusters × Top-3) | 1 row/cluster × PCM | `08` | observed (verify summary) |
| `mcdm_full_scores_by_cluster.csv` | 117 (29 + 29 + 29 + 30) | 1 row/cluster × survivor | `08` | observed |
| `recommendation_cards.md` | 4 cards | 1 card/cluster | `09` | exists on disk, regenerated against current results — output still not committed to the repo |

## Main algorithms

pvlib SPA sun-rise/transit/set · pvlib solar position + Ineichen clear-sky · Magnus-formula RH ·
ERA5 real per-point elevation from time-invariant geopotential (`00c`) · ERA5 accumulated-field
de-accumulation, now a direct pass-through of the per-step value (the old `diff()`-based
00Z/12Z-reset logic is retired — see "What remains" below) · nearest-neighbour ERA5 grid snapping ·
nearest-in-time (<= 3 h) cross-source matching · per-season quantile-mapping bias correction
(`03b_agreement_analysis.py`) · physical-bounds -> NaN validation · Hampel/MAD outlier flagging over
sun-event occurrences · hierarchical imputation (interpolate -> ffill/bfill -> point/zone/global
median -> MICE `IterativeImputer`) · Yeo-Johnson skew diagnostic · Savitzky-Golay smoothing
diagnostic · Pearson/Spearman correlation · VIF · MinMax scaling with a chronological 70 % train fit
· PCA (temperature/elevation block, 95 % variance) · z-standardisation · Gaussian Mixture
(**diagonal** covariance) with BIC / silhouette / Davies-Bouldin / Calinski-Harabasz model selection
· K-Means comparison · population-weighted cluster profiling · MICE + Random-Forest +
Predictive-Mean-Matching PCM property imputation · Gaussian Tm-fitness transform (sigma = 4 K) ·
Shannon-entropy criterion weighting blended 0.5/0.5 with a fixed prior (`AHP_PRIOR`; a placeholder, no AHP elicitation) · TOPSIS (shared [0,1]
normalization basis, no extra vector renormalization) · Grey Relational Analysis (zeta = 0.5) ·
PROMETHEE II · VIKOR (with both the C1 advantage and C2 stability compromise checks) · Borda count ·
Kendall's W · regime-dependent clear-sky-reliability charging cap (`07b`, now genuinely
regime-differentiating for 2 of 4 clusters) · Monte Carlo rank-stability analysis (`09b`, 2,000 draws default)
· backward-Euler grey-box lumped-enthalpy PCM tank physics simulation (`10`).

## Validation strategy actually present

Four layers now exist in `era5-uttarakhand/`:

1. **Cross-source** — `03_plots_raw.py` / `03b_interactive_raw_qa.py` compute ERA5-vs-NASA-POWER
   MBE / RMSE / Pearson *r* per variable and write `C_era5_vs_power_stats.csv`, and
   `03b_agreement_analysis.py` now makes and records an explicit bias-correction decision
   (`outputs/bias_decision_uttarakhand.txt`): GHI noon MBE = +19.6 W/m², r = 0.759, branch
   **QUANTILE_MAP**, with a per-season quantile-mapping table. This closes what used to be a real
   gap (disagreement measured but never acted on).
2. **Internal statistical** — `04` step 13 hard gate; `05`'s BIC / silhouette / Davies-Bouldin /
   Calinski-Harabasz table plus a K-Means silhouette comparison; `08`'s Kendall's W per cluster and
   VIKOR compromise checks (C1 advantage + C2 stability, both now actually evaluated).
3. **Monte Carlo rank stability** — `09b_monte_carlo_stability.py`, 2,000 draws/cluster (default) over
   Dirichlet-perturbed weights and jittered PCM properties, reporting Top-3-inclusion and Top-1-
   retention probabilities per candidate per cluster.
4. **Physics-based simulation** — `10_physics_validation.py`, a backward-Euler grey-box
   lumped-enthalpy PCM tank model, cross-checking the MCDM consensus ranking against simulated
   annual solar fraction (Spearman rho per cluster).
5. **Post-hoc verification suite** — `verify_01`…`verify_04` re-open the saved outputs and
   regenerate independent diagnostics. See
   `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`, including two real defects in that suite.

**Still not present for Uttarakhand:** external climate classification (Köppen-Geiger / NBC-ECBC)
and bootstrap cluster stability (ARI-based).

## Research gaps and novelty mapping

### Important disambiguation

Two distinct systems exist in this project and must not be conflated:

- **N1–N6** are the framework doc's own novelty positioning for Objective 1.
- **RG1–RG5** are the research gaps for the **broader, multi-objective project** (climate-aware PCM
  recommendation, design optimisation, DRL control, integrated prototype, experimental validation).
  They do not appear in the Objective 1 plan document itself.

Neither list is reproduced verbatim inside `era5-uttarakhand/`; the mapping below is derived from
what the Uttarakhand pipeline demonstrably does.

### Phase -> novelty-claim mapping for Uttarakhand

| Phase | Novelty contribution | How Uttarakhand implements it | Verdict |
|---|---|---|---|
| 1 — Data Collection | Population-weighted sampling | 45 points, 87.5 % coverage target, 10,475,711 people, ERA5-lattice-aligned, sun-event-aligned | **Delivered** |
| 2 — Combine + Tier-2 | Two independent sources cross-checked | ERA5 + NASA POWER at identical points/instants; full agreement statistics computed | **Delivered, but the disagreement is never acted upon** |
| 3 — Climate Signature | Two-tier signature (sun-event + true daily integral) | 18 indices; Tier-2 canonical where available; PCA on the thermodynamic block only | **Delivered — and it insulated the clustering matrix from the pipeline's largest data defect** |
| 4 — Regime Clustering | Discovered regimes, not hand-picked zones | GMM **diagonal** covariance, K = 4 by automatic rank-sum vote over silhouette/DB/CH (manual override available); lat/lon excluded | **Delivered** — clusters are spatially coherent and elevation-ordered without clustering on geography (silhouette 0.362). Stability checked once by hand (subsample ARI 0.90), not in the pipeline; no external classification |
| 5 — Feasibility Filtering | Corrected 42–70 °C SWH-specific PCM band | Band enforced; melting window [52, 65] °C at `Tm_target = 57` (regime-capped to 56.51/55.16 for Clusters 2/3) | **Delivered, with one filter still a documented no-op.** Corrosion veto is now implemented (2026-09) — the database DOES carry `corrosion_class` data (assigned in `06`), it's just that all 55 current candidates are organic (`low_organic`), so the veto has nothing to reject yet; it activates automatically once an inorganic candidate is added. The 5th-percentile-day charging-feasibility filter is still unimplemented (needs a daily GHI percentile per cluster). Regime-capping differentiates Cluster 3's survivor set (29/29/29/30) |
| 6 — MCDM Ranking | Top-3 with explicit method-agreement reporting | TOPSIS + GRA + PROMETHEE II + VIKOR, entropy/AHP weights, Gaussian Tm fitness, Borda, Kendall's W | **Delivered** — four independent methods, Kendall's W 0.782–0.842 per cluster, VIKOR now correctly reports compromise sets (Clusters 2 and 3) instead of false single winners |
| 7 — Physics Validation | Ranking compared with a physics model (not "physics-validated") | Backward-Euler grey-box lumped-enthalpy tank model (`10_physics_validation.py`), Spearman rho of consensus rank vs. simulated solar fraction per cluster | **Delivered; agreement weak and not statistically significant, so predictive validity was not established** — 0% of simulations land in the 54–84% literature benchmark band (actual ~12–20%); per-cluster rho ranges −0.338 to +0.105, n = 20, all p >= 0.14. This is a genuine finding once two solver bugs were fixed (and later a Phase 3/Phase 7 sizing inconsistency reconciled — see `09_PHASE_7_AUDIT.md`), not evidence the model is broken |
| 8 — Recommendation Cards | Per-regime explainable output | 4 cards; population-weighted profiles; Top-3 with per-method scores and Kendall's W | **Delivered**; regenerated against the current, corrected results; output still not committed (git-ignored) |

### The central finding against the novelty claim — PARTLY RESOLVED (2026-09, K = 4 since 2026-10)

The framework's core proposition is that **different climate regimes should receive different PCM
recommendations.** This section used to report that Uttarakhand did **not** demonstrate it: all
regimes of the old K = 5 run returned the same feasibility survivors and the same #1 PCM (RT60, in that run). That
was traced to a real bug, not a mathematical inevitability of a constant `Tm_target`: the
regime-dependent Tm cap in `07b_charging_feasibility.py` divided its own signal (`poor_day_kt`) by
`kt_mean`, collapsing to a coefficient-of-variation measure that could never differentiate clusters
regardless of how sunny or cloudy they actually were — this is why the script always printed "0/5
clusters where the regime cap actually lowers Tm_target," not because the cap was disabled or
optional.

**Fixed.** Using `poor_day_kt` directly, the regime cap now lowers the target for the two
cloudier/higher regimes. In the current K = 4 run: Cluster 3 (high Himalaya, `Tm_target` =
55.16 °C) gets its own survivor set and a different MCDM consensus #1, **PureTemp 53** — a real,
climate-driven recommendation. Cluster 2 (56.51 °C) keeps PureTemp 58 at #1 but gets a different
Top-2/3. **Clusters 0 and 1 share `Tm_target` = 57 °C and an identical Top-3** (PureTemp 58 /
n-Octacosane (C28) / PlusICE A58) — that overlap is a legitimate finding (the warm plains and the
mid-hills don't need a different melting-window target), not a bug. Phase 7's physics simulation
(once its own two bugs were fixed — see `09_PHASE_7_AUDIT.md`) is where those two regimes do
differ (≈19.1 % vs ≈20.2 % solar fraction), and it shows the starkest regime difference of all:
Cluster 3 never reaches the delivery target in the simulated year. Per-cluster Spearman rho between
MCDM rank and simulated solar fraction ranges from −0.338 to +0.105, n = 20 per cluster, all p >=
0.14: weak agreement that is not statistically significant, so it is not evidence that the ranking
predicts physical performance.

### Phase -> broader-project mapping

| Phase | Feeds | Nature of the contribution |
|---|---|---|
| 1–2 | Climate-data foundation | A validated 10-year, 45-point, dual-source Uttarakhand climate dataset |
| 3–4 | Climate-aware recommendation (Objective 1's own gap) | Regime discovery from a physically justified signature (sampled at population-weighted points; the GMM fit is not population-weighted) |
| 5–6 | Climate-aware recommendation | Per-regime PCM screening and multi-method ranking |
| 7 | Experimental/physics validation | **Addressed** — grey-box lumped-enthalpy tank simulation (`10_physics_validation.py`), run and validated against `scipy.integrate.solve_ivp`; an honest negative benchmark-match result (0% in-band) is itself a usable input to those objectives |
| 8 | Design optimisation and hardware objectives | Per-regime PCM recommendations are the input those objectives would consume |
| — | Real-time DRL control | Not addressed — explicitly out of scope for Objective 1 |

### What this mapping does not claim

- That Objective 1 addresses the DRL-control, design-optimisation or hardware-prototype gaps — it
  does not; it produces the input they consume.
- That the K = 4 partition is externally validated — no Köppen-Geiger or NBC/ECBC comparison exists.
- That the Top-3 ranking is physics-confirmed — Phase 7 was built and run, but per-cluster Spearman
  rho (−0.338 to +0.105, all p >= 0.14) shows only weak/no agreement between the MCDM rank and
  simulated solar fraction; report this honestly rather than as confirmation.
- That the once-identical-across-regimes result was a correct mathematical outcome of a constant
  `Tm_target` — it was traced to a real bug (`07b`'s regime cap dividing away its own signal) and is
  now fixed; in the K = 4 run Clusters 2 and 3 get a lower target, and Clusters 0-2 sharing a Top-1
  pick (Clusters 0 and 1 a full Top-3) is the remaining, legitimate part of that finding.

## What remains

Taken directly from `NEXT_STEPS.md` and `README.md`'s "Notes / known limitations", plus what this
audit confirmed against the artefacts. Full detail and priority ranking in
`12_FINAL_READINESS_REPORT.md`.

Items 1-5 below were open when this section was first written; all five are now RESOLVED (2026-09).
Kept here as a record, with each item's resolution noted:

1. **~~Resolve the ERA5 GHI magnitude anomaly.~~ RESOLVED.** The root cause was `deaccumulate()` in
   `02_combine_uttarakhand.py` assuming an old ERA5 accumulation convention that the current
   CDS/cfgrib pipeline doesn't use — it was computing a "delta of hourly totals" instead of the
   hourly totals themselves, deflating GHI ~10x. Fixed to return the raw per-step value directly.
   Post-fix: noon GHI averages ~683 W/m², cross-source agreement with NASA POWER is MBE=+19.6 W/m²,
   r=0.759 (was MBE=-602 W/m², r=-0.03). See `04_PHASE_2_AUDIT.md` Part A.3.
2. **~~Replace the flat 1200 m elevation proxy~~ RESOLVED.** `00c_attach_elevation.py` now attaches
   real per-point elevation (196m-2510m) from ERA5's time-invariant geopotential field.
3. **~~Restore differentiation between regimes.~~ RESOLVED.** The root cause was the `07b`
   regime-cap normalization bug described above, not a need to simply "run 07b before 07" (it was
   already being run — it just couldn't produce a differentiating result). Fixed; in the K = 4
   run Clusters 2 and 3 get a real, lower `Tm_target`.
4. **~~Implement Phase 7~~ RESOLVED.** `10_physics_validation.py` exists, has been run, and had two
   solver bugs fixed (backward-Euler numerator error, one-directional latent-heat accumulator) —
   see `09_PHASE_7_AUDIT.md`.
5. **~~Add PROMETHEE II / VIKOR and Monte Carlo stability~~ RESOLVED.** Both implemented and run —
   `08_mcdm_ranking.py` now uses all four methods, and `09b_monte_carlo_stability.py` runs 2,000
   draws/cluster by default (5,000 with `--draws 5000`).
6. **Commit the ~10 small result CSVs** so paper numbers trace to files rather than plot internals —
   still open; `data/processed/` remains git-ignored.
7. **Fix `monsoon_index`** by adding `PRECTOTCORR` to `01b`'s `POWER_PARAMETERS`, or keep reporting
   it as a 3×/day ERA5 proxy — `NEXT_STEPS.md` explicitly says *don't* fix it now; still open by
   design, not an oversight.

## Documentation map

| File | Contents |
|---|---|
| `00_MASTER_OVERVIEW.md` | This file — pipeline status, architecture, novelty/research-gap mapping |
| `01_PROJECT_CONTEXT.md` | Scope decision, phase numbering, sprint status, known internal inconsistencies |
| `02_DATA_SOURCES_AND_VARIABLES.md` | Every data source, variable, bound and signature index |
| `03_PHASE_1_AUDIT.md` | Data collection **+ spatial and temporal processing justification** |
| `04_PHASE_2_AUDIT.md` | Combine, Tier-2 repair, **ERA5 de-accumulation, solar geometry, derived solar variables, cross-source validation, and the full 13-step quality control** |
| `05_PHASE_3_AUDIT.md` | Climate signature **+ feature-to-PCM-property mapping** |
| `06_PHASE_4_AUDIT.md` | Regime clustering |
| `07_PHASE_5_AUDIT.md` | PCM database and feasibility filtering |
| `08_PHASE_6_AUDIT.md` | MCDM ranking engine |
| `09_PHASE_7_AUDIT.md` | Physics validation — implemented, run, two solver bugs fixed |
| `10_PHASE_8_AUDIT.md` | Recommendation cards |
| `13_LITERATURE_MAPPING.md` | The pipeline's complete citation footprint and the gaps to close |
| `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md` | Plot inventory, verification suite, and 13 figure defects |
| `12_FINAL_READINESS_REPORT.md` | Implementation issues, reproducibility audit, final verdict |
| `CONSOLIDATION_SUMMARY.md` | What was merged into what, and why |


---

# Source File 1: 01_PROJECT_CONTEXT.md
Source: `docs/uttarakhand/01_PROJECT_CONTEXT.md`

# 01 — Project Context

## Identity

"OBJECTIVE 1 — Climate-Region-Aware PCM Recommendation Framework," Group 12, B.Tech CSE Final
Year, Amrita School of Engineering. This documentation covers the **Uttarakhand** state pipeline,
implemented in `PCM-Selection-ML-model/era5-uttarakhand/`.

The Uttarakhand scripts cite the governing plan document as **v3.0** in every Phase 2–8 docstring
(`02b`, `04b`, `04`, `06`, `07`, `07b`, `08`, `09`, `05_cluster_uttarakhand`). The single
exception is `05_cluster_regions.py`, which still cites **v2.0 §7** — this is the unrun
multi-state script, and its version lag is visible in its own docstring.

The plan document itself is **not present inside `era5-uttarakhand/`**. Every plan reference in
this documentation set is therefore recorded as "cited by the script", not verified against the
document.

## Scope decision recorded in the source files

`NEXT_STEPS.md`, line 3:

> Scope decision for this sprint: **finish Objective 1 on Uttarakhand alone.** Cross-state
> clustering (the original 4-state plan v3.0 design) is real future work, already documented and
> state-parameterised, but it is not required to defend Objective 1 as a working framework. Don't
> spend time trying to onboard another state's data yet.

`README_PREPROCESSING.md` restates it:

> **You do not need to cluster across other states to finish Objective 1.** The objective
> statement is "cluster meteorological data and identify Top-2/Top-3 PCM candidates per climatic
> regime" — nothing requires those regimes to span state boundaries.

`05_cluster_uttarakhand.py`'s docstring gives the same justification and adds the expected
within-state structure: "the high-altitude Himalayan belt around Chamoli/Pithoragarh vs. the Doon
Valley around Dehradun vs. the Terai plains around Udham Singh Nagar/Haridwar are very plausibly
different regimes — elevation alone spans roughly 200-2000m of populated terrain here."

## Explicit "do not do this now" list

`NEXT_STEPS.md`'s "What to explicitly not do right now" section is unusually specific and is part
of the audit trail:

| Item | Instruction in the source file |
|---|---|
| Other states' data | "Don't onboard Rajasthan/Assam/Tamil Nadu data. `05_cluster_regions.py` stays untouched and ready for later." |
| TabTransformer/VAE encoder ablation | "Don't build" — "explicitly optional-only in the plan doc and adds nothing to Objective 1's core claim" |
| Per-point real elevation | **Done** — `00c_attach_elevation.py` now attaches real per-point elevation (196m-2510m) from ERA5 geopotential, replacing the flat 1200m default this item originally flagged |
| 5,000-draw Monte Carlo | "Don't run … unless Phase 5/6 finishes with time spare … it is genuinely optional" |
| Fixing `monsoon_index` via `PRECTOTCORR` | "Don't try" — "flag the proxy limitation in text instead, it costs no correctness in the ranking (monsoon_index isn't a ranking criterion, it's descriptive of the regime)" |

## Phase numbering — as used by the Uttarakhand scripts

| Phase | Name in the Uttarakhand docstrings | Script(s) |
|---|---|---|
| 0/1 | Sampling design + raw download | `00a`, `00b`, `01`, `01b`, `00_unzip_accum` |
| 1 | Combine (ERA5 + NASA POWER merge) | `02_combine_uttarakhand.py` |
| 2 (Repair 1) | Daily-integral aggregates | `02b_build_daily_aggregates.py` |
| 2 | Preprocessing and Quality Control (13 steps) | `04_preprocess_uttarakhand.py` |
| 3 | Climate Signature Construction (Tier 1 + Tier 2) | `04b_climate_signature.py` |
| 4 | Climate Regime Clustering | `05_cluster_uttarakhand.py` (`05_cluster_regions.py` = multi-state, unrun) |
| 5 | PCM database + Feasibility Filtering | `06`, `07`, `07b` |
| 6 | Multi-Criteria Ranking Engine | `08_mcdm_ranking.py` |
| 7 | Physics-Based Validation | `10_physics_validation.py` (run; see finding below — a corrected result) |
| 8 | Explanation and Final Output | `09_recommendation_cards.py` |

Note the numbering quirk: the Uttarakhand `README.md` labels `02_combine_uttarakhand.py` as
"PHASE 2 — COMBINE" in its pipeline diagram, but `README_PREPROCESSING.md` and
`PREPROCESSING_STEPS.md` label the same script "Phase 1". Both labellings appear in the source
files; neither is corrected here.

## Sprint status recorded in `NEXT_STEPS.md`

**Update:** `NEXT_STEPS.md`'s status table has since been rewritten (2026-09) to reflect the actual
run state below — the "overtaken by the run" gap this section originally documented is closed.
Kept here as a record of what the table used to say and why it was wrong at the time:

| Phase | `NEXT_STEPS.md` status (as of early Sept 2026) | Current state (post 2026-09 fixes) |
|---|---|---|
| 1. Data Collection | "**Done.** Points confirmed …, ~87.5% population coverage" | Confirmed — 45 points, 10,475,711 population; real per-point elevation attached |
| 2. Preprocessing & QC | "`02b` confirmed run … `04` code delivered — confirm it's actually been run" | `04` run: 489,105 output rows, qc_report.txt 5/5 PASS |
| 3. Climate Signature | "Code delivered …, **not yet confirmed run**" | Run — real `elevation_m` (~0.37 PCA loading on PC1), not the old pressure-derived `elev_proxy` |
| 4. Clustering | "Code delivered …, **not yet confirmed run**" | Run at **K = 4** (re-chosen from K = 5 in 2026-10: best DB/CH, tied-best silhouette, most stable); sizes **10/23/9/3** |
| 5. Feasibility | "Code delivered, **not yet run**" | Run — survivor counts **29/29/29/30** per cluster (Cluster 3 has its own set, since the regime-cap bug in `07b` is fixed) |
| 6. MCDM Ranking | "Code delivered, **not yet run**" | Run — four methods (TOPSIS+GRA+PROMETHEE+VIKOR); the high-elevation Cluster 3 genuinely differs (PureTemp 53, not PureTemp 58); Clusters 0 and 1 rank identically |
| 7. Physics Validation | "**Not written.**" | Written and run (`10_physics_validation.py`) — two model bugs fixed; corrected result is 0% within the 54-84% benchmark band (~12-20% actual), down from a bug-inflated 92%. A later sizing reconciliation (Phase 3/Phase 7 tank/PCM/collector consistency) left this essentially unchanged — see `09_PHASE_7_AUDIT.md` |
| 8. Recommendation Cards | "Code delivered, **not yet run**" | Run — `recommendation_cards.md` regenerated against all current fixes (still git-ignored, so not in this repo) |

## Known internal inconsistency: PCM database size — RESOLVED in NEXT_STEPS.md (2026-09)

Three source files in `era5-uttarakhand/` used to disagree about the PCM database:

- `06_build_pcm_database.py` (docstring, lines 1–21): **55 rows** — 24 Literature, 14 Rubitherm
  Technologies, 7 Pluss Advanced Technologies, 5 PureTemp, 4 PCM Products Ltd., 1 CrodaTherm.
- `NEXT_STEPS.md` used to say "**~25 candidates total**" and "PCM database is ~25 rows, not
  40-60" — **this has since been corrected in `NEXT_STEPS.md` to state 55 rows**, matching `06`.
- `07_feasibility_filter.py` (line 158) used to print "your database (25 rows) is thin for this" (fixed: it now prints the actual row count) in
  its low-survivor warning message — this string is stale (never triggers in practice since
  survivor counts are 27-30/cluster, well above whatever threshold prompts that message) but has
  not been edited.

**Resolution from the artefacts:** the committed
`PCM_data/PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv` has exactly **55 rows** with
exactly the manufacturer breakdown `06` claims, and the committed plot
An earlier capture of `data/plots/verify_feasibility/06_summary.png` (since replaced by `06_feasibility_summary.png`) reported 55 PCM rows per cluster. The 25-row figures
in `NEXT_STEPS.md` and `07`'s warning string are stale text from an earlier database generation.

An earlier 25-row generation is independently evidenced: `data/plots/verify_feasibility/` and
`data/plots/verify_ranking/` each contain a second summary PNG under a different filename, from a
run with a 25-row database and a completely different Top-3 (RT54HC / RT55 / RT64HC). See
`11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`.

## Other stale text carried in the source files

| Item | Where | Correct value |
|---|---|---|
| "133 points" | `05c_explore_interactive.py` docstring | 45 |
| "hot dry Apr-Jun, NE monsoon Oct-Dec" | `03_plots_raw.py` docstring, check E | `PREPROCESSING_STEPS.md` has the right one: "hot foothill/Terai summer Apr–Jun, southwest monsoon Jun–Sep, cold high-altitude winter Dec–Feb" |
| `TN_CENTER = [10.9, 78.5]` | `05d_plots_comprehensive.py` line 72; `05c` line 399 | Uttarakhand's point-set mean, approximately [29.7, 79.0] |
| "10/10 Rubitherm RT rows and 8/8 Pluss savE rows" (an 18-row dataset) | `PCM_data/PCM_data/01_preprocess.py` docstring | The `IN_PATH` it reads has 55 records |
| plan **v2.0** §7 | `05_cluster_regions.py` | Every other Phase 2–8 script cites v3.0 |
| `CLIMATE_COMBINED_FILE`, `PROCESSED_NAMED_DIR`, `PROCESSED_GRID_DIR` | `config.py` | Dead paths — no current script writes to them |

None of these affects a computed result. They are recorded because a reader of the source will
otherwise trip over them.

## Uttarakhand-specific contextual notes from the source files

**Terrain is the defining constraint.** `README_PREPROCESSING.md` used to state:

> `02_combine_uttarakhand.py` uses a flat **1200m** proxy for every point's solar-geometry
> calculations, not real per-point elevation. … Uttarakhand's populated terrain genuinely spans
> roughly 200m (Terai plains near Udham Singh Nagar/Haridwar) to 2000m (hill towns), and elevation
> drives both solar-geometry inputs (air mass, clear-sky irradiance) and the temperature-based
> indices (HDD18/CDD24, Ta_mean) directly. This is plan v3.0's "Repair 2," written with
> Uttarakhand specifically in mind.

**RESOLVED (2026-09).** `00c_attach_elevation.py` now attaches real per-point elevation (196m-2510m,
from ERA5's time-invariant geopotential field) to every point, and `02_combine_uttarakhand.py` uses
it for solar geometry (the flat 1200m constant survives only as a fallback for a point missing
`elevation_m`). `README_PREPROCESSING.md` has been updated accordingly.

**Small N.** With only 45 points, `README_PREPROCESSING.md` flags two QC steps for extra
scepticism: step 4's spatial-zone imputation fallback ("noticeably coarser zones with 45 points to
group") and step 11's VIF ("computed over fewer independent spatial samples"). It also warns that
a high silhouette is "more likely to mean an over-simple signature than a genuinely crisp regime
split" at this N, and that K should realistically be 2–4 rather than higher.

**Corrosion mechanism — implemented (2026-09), still can't activate yet.** `NEXT_STEPS.md`
anticipates that "the corrosion veto [will] bite for high-monsoon-humidity Uttarakhand clusters
(Terai/valley points during Jun-Sep) … same veto, different physical mechanism, worth noting in
text." `07_feasibility_filter.py` now implements the veto logic (a `corrosion_class="check_manually"`
candidate fails if that cluster's HSI exceeds the 75th percentile across all clusters) — but it
still can't bite for the reason this section originally gave: every one of the 55 database
candidates is organic (`corrosion_class="low_organic"`), so there's nothing for the veto to reject.
It will activate automatically once an inorganic candidate (e.g. a salt hydrate) is added to the
database — a data-coverage gap now, not a missing-logic gap.

**`Tm_target` — RESOLVED (2026-09), was the dominant cause of identical results, no longer is.**
`04b_climate_signature.py` sets a baseline `Tm_target_C = 57` for every point by design
(`T_DELIVERY_C = 50` + `DT_APPROACH_C = 7`, "indirect-system assumption"). This claim used to be
accurate: the melting-window filter and Gaussian Tm-fitness criterion, both driven by `Tm_target`,
made every regime of the old K = 5 run return identical survivor sets and an identical #1 PCM
(PureTemp 58/RT60, depending on which pre-fix run). The actual cause was a bug in `07b_charging_feasibility.py`: its
regime-dependent Tm cap divided its own signal (`poor_day_kt`) by `kt_mean`, collapsing to a
coefficient-of-variation measure that could never differentiate clusters — this is why it printed
"0/5 clusters where the regime cap actually lowers Tm_target" on every run, not because the cap was
disabled. Fixed to use `poor_day_kt` directly: in the current K = 4 run Clusters 2 (56.51 °C) and
3 (55.16 °C) get a real, lower `Tm_target`, and the high-elevation Cluster 3's MCDM consensus #1 is
genuinely different (PureTemp 53, not PureTemp 58). Clusters 0 and 1 still share `Tm_target` =
57 °C and an identical Top-3 — that part is a legitimate finding (those regimes really don't need
a different target), not a remaining bug. `08_mcdm_ranking.py` still detects and prints this explicitly.

## What this documentation set does not claim

- It does **not** import any number, PCM name, cluster count, methodology detail, or conclusion
  from the Rajasthan, Tamil Nadu, or Assam pipelines.
- Where a value could not be verified inside `era5-uttarakhand/` it is marked **"not available in
  the source files."**
- Row counts recovered from committed plot artefacts are labelled *(observed)*; counts derived
  arithmetically from script constants are labelled *(expected)*.
- Approximate values read off a rendered chart (rather than parsed from a CSV) are marked as
  approximate at the point of use.


---

# Source File 2: 02_DATA_SOURCES_AND_VARIABLES.md
Source: `docs/uttarakhand/02_DATA_SOURCES_AND_VARIABLES.md`

# 02 — Data Sources and Variables

All entries below are taken from the Uttarakhand scripts themselves
(`01_download_era5_uttarakhand.py`, `01b_download_nasapower.py`, `00a_build_population_grid.py`,
`02_combine_uttarakhand.py`, `02b_build_daily_aggregates.py`, `04_preprocess_uttarakhand.py`,
`04b_climate_signature.py`, `06_build_pcm_database.py`) or from the committed data artefacts.

## Primary data sources

### ERA5 (ECMWF Reanalysis v5)

- **Provider**: Copernicus Climate Data Store (CDS), accessed via `cdsapi`
- **Product**: `reanalysis-era5-single-levels`, hourly, `product_type: ["reanalysis"]`
- **Format requested**: `data_format: "netcdf"`, `download_format: "unarchived"`
- **Spatial extent**: the bounding envelope of `population_grid_points.csv`, padded **0.5°**
  (`load_points_bbox(pad=0.5)`) — *not* the whole state
- **Temporal coverage**: 2016–2025 (10 full calendar years), all days
- **Hours requested**: computed dynamically from `suntimes.csv`, not fixed clock hours — three
  circular (mod-24) windows around sunrise / solar noon / sunset, each padded `HOUR_MARGIN = 1`
- **Call structure**: 10 years × 12 months × 2 variable types = **240 API calls**
- **Output naming**: `data/raw/era5/points/era5_UK_points_{year}_{month}_{instant|accum}.nc`
- **Status tracking**: `data/raw/era5/download_status_points.csv` (fields: timestamp, year, month,
  var_type, status, filepath, size_mb, note). Retry policy `MAX_RETRIES = 3`, `RETRY_WAIT = 60 s`.
  A file under 50,000 bytes is treated as a corrupt download and removed.
- **Separation from an older archive**: `config.py` keeps `RAW_POINTS_DIR` /
  `POINTS_DOWNLOAD_STATUS_FILE` distinct from `RAW_GRID_DIR` / `DOWNLOAD_STATUS_FILE`; the
  docstring states the new pipeline "**does not touch** the old `data/raw/era5/grid/` archive".

**ERA5 variables — INSTANT group** (`INSTANT_VARS`, analysis fields):

| CDS variable | Short name | Unit as delivered | Converted to |
|---|---|---|---|
| `2m_temperature` | `t2m` | K | `era5_T_amb` (°C) |
| `2m_dewpoint_temperature` | `d2m` | K | `era5_T_dew` (°C), and `era5_RHum` via Magnus |
| `10m_u_component_of_wind` | `u10` | m/s | `era5_W_spd`, `era5_W_dir` |
| `10m_v_component_of_wind` | `v10` | m/s | `era5_W_spd`, `era5_W_dir` |
| `total_cloud_cover` | `tcc` | 0–1 fraction | `era5_cloud_cover` |
| `surface_pressure` | `sp` | Pa | `era5_P_atm` (hPa) |

**ERA5 variables — ACCUM group** (`ACCUM_VARS`, forecast fields):

| CDS variable | Short name | Unit as delivered | Converted to |
|---|---|---|---|
| `surface_solar_radiation_downwards` | `ssrd` | J/m² (accumulated) | `era5_GHI` (W/m²) |
| `mean_surface_direct_short_wave_radiation_flux` | `msdwswrf` | W/m² (mean rate) | `era5_DNI` (W/m²) |
| `surface_thermal_radiation_downwards` | `strd` | J/m² (accumulated) | `era5_LW_down` (W/m²) |
| `total_precipitation` | `tp` | m (accumulated) | `era5_precipitation` (mm) |

The accum request additionally downloads every target hour's **immediate predecessor**:
`ACCUM_HOURS = INSTANT_HOURS union {(h - 1) mod 24 for h in INSTANT_HOURS}`, because
`deaccumulate()` in `02_combine_uttarakhand.py` used to recover hourly flux by `diff()` (since 2026-09 it is a pass-through, so this extra hour is no longer needed).

### NASA POWER

- **Provider**: NASA Langley Research Center, Prediction Of Worldwide Energy Resources
- **Endpoint**: `https://power.larc.nasa.gov/api/temporal/hourly/point` — **hourly** point data,
  no API key required
- **Community**: `RE`
- **Time standard requested**: `UTC`
- **Parameters** (`POWER_PARAMETERS`): `ALLSKY_SFC_SW_DWN, CLRSKY_SFC_SW_DWN, T2M, RH2M, WS10M`
- **Coverage**: 2016–2025, one JSON per point per year -> 45 × 10 = **450 point-year caches**
- **Output naming**: `data/raw/nasapower/power_{point_id}_{year}.json`
- **Status tracking**: `data/raw/nasapower/download_status_power.csv`. `MAX_RETRIES = 3`,
  `RETRY_WAIT = 20 s`, `REQUEST_SLEEP = 1.0 s` between successful calls, `REQUEST_TIMEOUT = 60 s`.
  Files under 1,000 bytes are treated as corrupt.
- **Fill value handling**: `-999` is replaced with `NaN` in both `02_combine_uttarakhand.py` and
  `02b_build_daily_aggregates.py`.
- **Dual role**: only 3 of the ~8,760 hours/year are consumed by `02`'s sun-event merge; the full
  cache is re-read by `02b_build_daily_aggregates.py` to build true daily integrals.

> **Stated limitation, in `01b`/`02b`/`04b` docstrings and `README.md`:** `POWER_PARAMETERS` does
> **not** include precipitation (`PRECTOTCORR`). `monsoon_index` therefore remains an ERA5
> 3×/day proxy and never receives a Tier-2 "true" version.

### Population raster

- **Source**: WorldPop unconstrained global mosaic, India, UN-adjusted, 100 m, **2020**
- **URL**: `https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/IND/ind_ppp_2020_UNadj.tif`
- **Size**: ~1.5–2 GB, one-time, cached in `data/raw/population/`. Download auto-retries up to 5
  attempts and resumes via HTTP `Range` requests.
- **Stated assumption** (`00a` docstring): "WorldPop doesn't publish a distinct India raster per
  year at this resolution, so this pipeline uses a single static 2020 snapshot to weight sampling
  locations across the whole 2016-2025 study period. That's a standard simplifying assumption …
  not something this script tries to correct for."
- **Nodata handling**: `rio_mask(..., nodata=0, filled=True)` then `band[band < 0] = 0.0` —
  WorldPop's negative nodata sentinels are zeroed.

### State boundary

- **Source**: GADM v4.1, India administrative level 1, GeoJSON
- **URL**: `https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_1.json`
- **Filter**: `NAME_1 == "Uttarakhand"`, `uk.geometry.iloc[0]` (first matching geometry)
- **Failure mode**: raises with the full list of available `NAME_1` values if not found

### PCM property data

- **Raw input**: `PCM_data/PCM_data/data/PCM_Properties_55records_42_70C_dense.csv` (55 records)
- **Cleaned output** consumed by the pipeline:
  `PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv` (55 rows × 59 columns)
- **Cleaning method**: MICE + Random-Forest + Predictive Mean Matching
  (`PCM_data/PCM_data/01_preprocess.py`, `N_ITER = 8`, `N_DONORS = 3`, `RANDOM_STATE = 42`)
- See `07_PHASE_5_AUDIT.md` for the full composition and imputation audit.

## Sampling grid

| Parameter | Value | Source |
|---|---|---|
| Grid resolution | `GRID_RES = 0.25°` | `00a_build_population_grid.py` |
| Grid origin | `ERA5_ORIGIN_LAT = 90.0`, `ERA5_ORIGIN_LON = -180.0` | `00a` |
| Coverage target | `COVERAGE_TARGET = 0.875` | `00a` |
| Points selected | **45** | observed: 45 markers/popups in `data/plots/comprehensive/maps/A2_population_map.html` |
| Point-ID format | `UKP_0001` … `UKP_0045` (contiguous, no gaps) | observed |
| Latitude range | 28.875° N – 30.625° N | observed from map marker coordinates |
| Longitude range | 77.875° E – 80.125° E | observed |
| Population covered | **10,475,711** (sum of the 45 cells' WorldPop 2020 values) | observed from map popups |
| Largest cell | `UKP_0001` = 1,061,041 | observed |
| Smallest cell | `UKP_0045` = 85,265 | observed |

The columns written are `point_id, lat, lon, population, weight`, with `weight` renormalised over
the selected subset only.

## Derived variables computed in `02_combine_uttarakhand.py`

| Output column | Derivation | Notes |
|---|---|---|
| `era5_T_amb` | `t2m - 273.15` | values `< -5` or `> 60` set to `NaN` in this script |
| `era5_T_dew` | `d2m - 273.15` | |
| `era5_RHum` | Magnus: `100·exp(17.625·Td/(243.04+Td)) / exp(17.625·T/(243.04+T))`, clipped 0–100 | |
| `era5_W_spd` | `sqrt(u10² + v10²)` | m/s |
| `era5_W_dir` | `(degrees(atan2(u10, v10)) + 360) mod 360` | degrees |
| `era5_P_atm` | `sp / 100` | hPa |
| `era5_cloud_cover` | `tcc` passed through | 0–1 |
| `era5_GHI` | `deaccumulate(ssrd) / 3600`, clipped >= 0 | `< 0 -> 0`; `> 1400 -> NaN` |
| `era5_LW_down` | `deaccumulate(strd) / 3600`, clipped >= 0 | W/m² |
| `era5_precipitation` | `deaccumulate(tp) × 1000`, clipped >= 0 | mm |
| `era5_SZA` | pvlib `get_solarposition().zenith` | degrees |
| `era5_solar_azimuth` | pvlib `get_solarposition().azimuth` | degrees |
| `era5_GHI_clearsky` | pvlib `get_clearsky(model="ineichen").ghi` | W/m² |
| `era5_CSI` | `GHI / GHI_clearsky` clipped [0, 1.5]; forced 0 where `GHI_clearsky <= 10` | |
| `era5_DNI` | `msdwswrf` clipped [0, 1400] (primary); else `GHI / cos(SZA)` fallback | see `04_PHASE_2_AUDIT.md` Part A.7 |
| `era5_DHI` | `(GHI - DNI·cos(SZA)).clip(0)` | closure residual, not measured |

`ETR` (extraterrestrial radiation) is computed by `compute_solar()` but is **not** in
`ERA5_OUTPUT_VARS`, so it is not written to the combined CSV.

## NASA POWER columns carried into the combined CSV

`POWER_VARS = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "T2M", "RH2M", "WS10M"]`, written with a
`power_` prefix: `power_ALLSKY_SFC_SW_DWN`, `power_CLRSKY_SFC_SW_DWN`, `power_T2M`, `power_RH2M`,
`power_WS10M`.

## Point metadata and calendar columns

Written per row by `process_point()`: `point_id`, `lat`, `lon`, `population`, `weight`, `date`,
`event`, `time_utc`, `grid_lat`, `grid_lon`, `month`, `DOY`, `year`, `season`, `season_code`.

## Season classification (`SEASON_MAP` in `02_combine_uttarakhand.py`)

| Months | Season | Code |
|---|---|---|
| Dec, Jan, Feb | **Winter** | 1 |
| Mar, Apr, May | **Summer** | 2 |
| Jun, Jul, Aug | **Monsoon** | 3 |
| Sep, Oct, Nov | **Retreat** | 4 |

Monsoon is **3 months (JJA)** in the season column. Note the inconsistency documented in
`03_PHASE_1_AUDIT.md`: `04b_climate_signature.py` computes `monsoon_index` over
**JJAS (Jun–Sep)**, which does not match `SEASON_MAP`'s JJA definition.

## Climate signature variables (`04b_climate_signature.py`)

### The 18 named indices

`INDEX_COLS` in `04b`, used for the correlation heatmap and distribution plots:

```
Ta_mean, Ta_p95, Ta_p05, DTR, GHI_daily_kWh, kt_mean, kt_std, SAI, CCI,
cloudy_frac, HDD18, CDD24, RH_mean, HSI, wind_mean, seasonality,
monsoon_index, elevation_m
```

### Tier 1 — sun-event-only indices (computed in `build_signature_tier1`)

| Index | Derivation from the 3 sun-events/day |
|---|---|
| `Ta_mean_proxy` | mean of the daily mean of (sunrise, noon, sunset) `era5_T_amb` |
| `Ta_p95_proxy` / `Ta_p05_proxy` | 95th / 5th percentile of that daily mean |
| `DTR_proxy` | mean of `era5_T_amb_noon - era5_T_amb_sunrise` — **explicitly a proxy, not Tmax-Tmin** |
| `GHI_mean` | mean noon `era5_GHI` (W/m²) |
| `GHI_daily_kWh_proxy` | half-sine approximation `(2/pi) · GHI_noon(kW) · daylength_hours` |
| `kt_mean_proxy` / `kt_std_proxy` | mean / std of noon `era5_CSI` |
| `SAI_proxy` | `sum(era5_GHI) / sum(era5_GHI_clearsky)` over all rows |
| `cloudy_frac_proxy` | fraction of days with noon `CSI < KT_CLOUDY_THRESHOLD (0.35)` |
| `CCI_proxy` | longest consecutive run of cloudy days |
| `HDD18_proxy` / `CDD24_proxy` | `sum(max(0, 18 - Ta_daily))` / `sum(max(0, Ta_daily - 24))` |
| `RH_mean` | mean `era5_RHum` over all rows (**no Tier-2 override**) |
| `HSI` | `RH_mean × fraction of rows with (T_amb - T_dew) < 3 K` (**no Tier-2 override**) |
| `wind_mean` | mean `era5_W_spd` (**no Tier-2 override**) |
| `seasonality_proxy` | `std / mean` of monthly-mean noon `era5_GHI` |
| `monsoon_index` | JJAS `era5_precipitation` sum / total precipitation sum — **proxy only, permanently** |
| `elevation_m` | **RESOLVED (2026-09):** used to be `mean(era5_P_atm) / 1013.25` (a pressure-ratio proxy, PCA loading -0.33/0.59 on PC1/PC2 — outsized and unexplained). Now real per-point elevation (196m-2510m) from ERA5's time-invariant geopotential field, attached by `00c_attach_elevation.py`; post-fix loading is a balanced ~0.37 on PC1. |

### Tier 2 — true daily-integral indices (from `02b_build_daily_aggregates.py`)

Written to `tier2_signature_uttarakhand.csv`, one row per `point_id`:

| Column | Derivation from the full NASA POWER hourly cache |
|---|---|
| `n_days_used` | days with >= `MIN_HOURS_PER_DAY = 20` **valid (non-NaN) values**, not just 24 timestamps present — **fixed 2026-09**: the gate used to count timestamps via `groupby(...).size()`, which NASA POWER's hourly API always returns as 24 regardless of how many are actually valid (missing readings come back as -999, replaced with NaN, but the timestamp row itself still exists), making the check a near no-op. Currently harmless either way — verified zero actual -999 values across all 450 point-year files in this cache — but fixed for future re-downloads/new states with real gaps. |
| `GHI_daily_kWh_mean` | mean of daily `sum(ALLSKY_SFC_SW_DWN) / 1000` |
| `kt_daily_mean` / `kt_daily_std` | daily `GHI/GHIcs` clipped [0, 1.5], guarded at `GHIcs > 0.05` |
| `SAI_true` | `sum(GHI_daily) / sum(GHIcs_daily)` |
| `cloudy_frac_true` | fraction of days with `kt_daily < 0.35` |
| `CCI_true` | longest consecutive cloudy-day run — **fixed 2026-09** to reindex onto a contiguous calendar-day range first (matching Tier-1's `CCI_proxy` safeguard); the old version computed run-lengths positionally over existing rows only, which could bridge a real missing-data gap into one artificially inflated run |
| `DTR_true_mean` | mean of daily `max(T2M) - min(T2M)` — **true diurnal range** |
| `Ta_mean_true`, `Ta_p95_true`, `Ta_p05_true` | mean / q95 / q05 of daily-mean `T2M` |
| `HDD18_true` / `CDD24_true` | degree-days from the true daily mean |
| `RH_mean_true`, `wind_mean_true` | mean of daily-mean `RH2M` / `WS10M` |
| `seasonality_true` | `std/mean` of monthly-mean daily GHI |

### Canonical-column rule (`CANON_MAP` in `04b`)

For each of `GHI_daily_kWh, DTR, kt_mean, kt_std, SAI, cloudy_frac, CCI, HDD18, CDD24, Ta_mean,
Ta_p95, Ta_p05, seasonality` the canonical column takes the **true Tier-2 value where present**
and falls back to the Tier-1 proxy otherwise. Both are kept side by side (`_proxy` / `_true`
suffixes) and both are **excluded from the clustering matrix** so only the canonical version
clusters.

`HSI`, `monsoon_index` and `elevation_m` have **no** Tier-2 counterpart in `CANON_MAP` and remain
sun-event-derived (`elevation_m` is real per-point elevation, not sun-event data, but has no daily
Tier-2 version either way since it's static per point). `GHI_mean` has no `_proxy` suffix and no
`CANON_MAP` entry, so it enters the clustering matrix directly as an ERA5 quantity.

**RESOLVED (2026-09) — `RH_mean`/`wind_mean` canonical fallback bug.** This section used to say
`RH_mean` and `wind_mean` had "no Tier-2 override" by design. That framing masked a real bug: `04b`
DOES define `CANON_MAP` entries for both (`RH_mean_true`, `wind_mean_true`), but the Tier-1 columns
were stored as plain `RH_mean`/`wind_mean` instead of `RH_mean_proxy`/`wind_mean_proxy` (every other
index follows the `_proxy` convention). The fallback logic looked for a column literally named
`RH_mean_proxy`, which didn't exist, so it silently resolved to NaN — overwriting the perfectly
good Tier-1 value — whenever Tier-2 coverage was missing for a point. Fixed by renaming the Tier-1
columns to the `_proxy` convention. Currently latent (zero actual impact) since this dataset has
100% Tier-2 coverage for all 45 points; fixed for future robustness. `wind_mean_true` and
`RH_mean_true` themselves are still correctly dropped from the clustering matrix by the `_true`
suffix rule once the canonical `RH_mean`/`wind_mean` columns are set.

### Derived PCM-facing quantities

**RESOLVED — this section described a formula version that predates even the 2026-09 fixes covered
elsewhere in this doc set.** The code comments in `04b_climate_signature.py` itself record the
history: "Previous code: DRAW_RATE_KG_PER_S = 60.0/1000/60 -> 0.001 kg/s (WRONG)" — that rate/volume
formula was missing water's density factor, making `L_required` ~1000x too small. The CURRENT
formula (verified against `04b_climate_signature.py` directly, lines 63-93 and 262-276):

```python
T_DELIVERY_C  = 50.0
DT_APPROACH_C =  7.0
TM_TARGET_C   = T_DELIVERY_C + DT_APPROACH_C          # 57 C, constant baseline for every point
                                                       # (regime-capped downward for some clusters
                                                       # by 07b_charging_feasibility.py — see
                                                       # 07_PHASE_5_AUDIT.md)

DRAW_VOLUME_L       = 300.0                           # litres/day (domestic household)
DRAW_MASS_KG        = DRAW_VOLUME_L * 1.0             # kg (water density ~1 kg/L)
CP_WATER            = 4.186                           # kJ/(kg*K)
ASSUMED_PCM_MASS_KG = 150.0                           # raised from an earlier 50kg after the
                                                       # draw-sizing fix above; SHARE_PCM=0.5 is
                                                       # imported from config.py

sig["T_mains_est_C"]        = sig["Ta_mean"] - 2.0
q_total_kJ                  = DRAW_MASS_KG * CP_WATER * (T_DELIVERY_C - sig["T_mains_est_C"])
sig["L_required_kJ_per_kg"] = (q_total_kJ * SHARE_PCM) / ASSUMED_PCM_MASS_KG
```

Current `L_required` range across the 45 points: approximately 113-190 kJ/kg. Notes still current:
- The `- 2.0` K mains-temperature offset is still unsourced in-code (a stated assumption, not a bug).
- `Tsoil_proxy_C = Ta_mean - 3.0` is still defined but no interaction term uses it now (`int_wind_x_TaMinusTsoil` was removed);
  it is dropped from the clustering matrix.

### 4 interaction terms

`int_GHI_x_ktstd`, `int_DTR_x_cloudyfrac`, `int_RH_x_TaMinusTm`, `int_CCI_x_1minusSAI`.

### PCA block

`PCA_BLOCK = ["Ta_mean", "Ta_p95", "Ta_p05", "HDD18", "CDD24", "RH_mean", "elevation_m"]` (was
`elev_proxy`, see the elevation note above), `StandardScaler` then
`PCA(n_components=0.95, random_state=42)`. Loadings written to `pca_loadings.csv`. The current run
retains **2 components** (PC1 explains 90.7% of variance, PC2 6.8%); loadings: Ta_mean(-0.394),
Ta_p95(-0.395), Ta_p05(-0.385), HDD18(0.360), CDD24(-0.358), RH_mean(0.378), elevation_m(0.373) on
PC1 — a balanced contribution, not the outsized -0.33/0.59 the old `elev_proxy` carried.

## Physical bounds table (`BOUNDS` in `04_preprocess_uttarakhand.py`)

| Column | Lower | Upper |
|---|---|---|
| `era5_GHI` | 0 | 1400 W/m² |
| `era5_DNI` | 0 | 1400 W/m² |
| `era5_DHI` | 0 | 900 W/m² |
| `era5_GHI_clearsky` | 0 | 1400 W/m² |
| `era5_CSI` | 0 | 1.5 |
| `era5_LW_down` | **50** | **600** W/m² |
| `era5_T_amb` | -30 | 55 °C |
| `era5_T_dew` | -30 | 40 °C |
| `era5_RHum` | 0 | 100 % |
| `era5_W_spd` | 0 | 50 m/s |
| `era5_P_atm` | **850** | **1060** hPa |
| `era5_cloud_cover` | 0 | 1 |
| `era5_precipitation` | 0 | 200 mm |
| `era5_SZA` | 0 | 180 ° |
| `power_ALLSKY_SFC_SW_DWN` | 0 | 1400 W/m² |
| `power_CLRSKY_SFC_SW_DWN` | 0 | 1400 W/m² |
| `power_T2M` | -30 | 55 °C |
| `power_RH2M` | 0 | 100 % |
| `power_WS10M` | 0 | 50 m/s |

Out-of-range values become `NaN` (never silently clipped) and are then imputed by step 4.
The `era5_P_atm >= 850 hPa` and `era5_LW_down >= 50 W/m²` bounds are the two that bite hardest for
Uttarakhand — see `04_PHASE_2_AUDIT.md` Part B.


---

# Source File 3: 03_PHASE_1_AUDIT.md
Source: `docs/uttarakhand/03_PHASE_1_AUDIT.md`

# 03 — Phase 1 Audit: Data Collection

**Scripts**: `config.py`, `00a_build_population_grid.py`, `00b_build_suntimes.py`,
`01_download_era5_uttarakhand.py`, `01b_download_nasapower.py`, `00_unzip_accum.py`

**Status**: **RUN** — evidenced by every downstream artefact in `data/plots/`. The raw files
(`data/raw/`) and `population_grid_points.csv` / `suntimes.csv` are listed in
`era5-uttarakhand/.gitignore` and are therefore **not present in this repository**.

---

## Purpose

Define *where* and *when* the pipeline samples Uttarakhand, then pull two independent climate
products for exactly those places and instants.

Two deliberate departures from a naive design, both stated in `README.md`:

1. **Population-weighted locations instead of a uniform state grid** — so results are
   representative of where domestic hot-water demand actually is, and so the sampling design is
   defensible against "why these locations?"
2. **Astronomically computed sun-event times instead of fixed clock hours** — sunrise, solar noon
   and sunset, per point, per day, so every sample sits at a physically meaningful instant of the
   solar cycle rather than at an arbitrary UTC hour.

---

## Inputs

| Input | Source | Cached to |
|---|---|---|
| State boundary | GADM v4.1, India admin level 1, GeoJSON, `NAME_1 == "Uttarakhand"` | `data/raw/boundary/gadm41_IND_1.json` |
| Population raster | WorldPop unconstrained global mosaic, India, UN-adjusted, 100 m, 2020 | `data/raw/population/ind_ppp_2020_UNadj.tif` (~1.5–2 GB) |
| ERA5 reanalysis | Copernicus CDS, `reanalysis-era5-single-levels`, hourly | `data/raw/era5/points/*.nc` |
| NASA POWER | `power.larc.nasa.gov/api/temporal/hourly/point`, community `RE` | `data/raw/nasapower/*.json` |

Credentials: `.cdsapirc` in the pipeline folder, or `CDSAPI_URL` / `CDSAPI_KEY` environment
variables. NASA POWER needs no key.

---

## Processing

### `config.py` — shared path anchoring

Not run directly. Anchors every path to `BASE_DIR = Path(__file__).resolve().parent`, so scripts
work from any working directory:

```
RAW_GRID_DIR                = data/raw/era5/grid/          (old full-state grid — untouched)
RAW_POINTS_DIR              = data/raw/era5/points/        (this pipeline)
DOWNLOAD_STATUS_FILE        = data/raw/era5/download_status.csv          (old)
POINTS_DOWNLOAD_STATUS_FILE = data/raw/era5/download_status_points.csv   (this pipeline)
RAW_POPULATION_DIR          = data/raw/population/
RAW_BOUNDARY_DIR            = data/raw/boundary/
RAW_POWER_DIR               = data/raw/nasapower/
POPULATION_GRID_FILE        = data/processed/population_grid_points.csv
SUNTIMES_FILE               = data/processed/suntimes.csv
COMBINED_POINTS_FILE        = data/processed/climate_uttarakhand_points.csv
PREPROCESSED_DIR            = data/preprocessed/
PLOTS_DIR                   = data/plots/
```

`ensure_data_dirs()` creates nine directories. `load_cds_credentials()` prefers environment
variables and falls back to parsing `.cdsapirc` (read `utf-8-sig`, tolerating a BOM), with
explicit error messages for missing/empty/incomplete config.

`CLIMATE_COMBINED_FILE`, `PROCESSED_NAMED_DIR` and `PROCESSED_GRID_DIR` are declared but no current
script writes to them — leftovers from the pre-points pipeline.

### `00a_build_population_grid.py` — sampling design

Method, verbatim from the docstring:

1. Clip the WorldPop raster to the Uttarakhand boundary polygon.
2. Aggregate pixel population onto a 0.25° lat/lon grid — "deliberately the same resolution as
   ERA5's native grid (not finer), and deliberately anchored to ERA5's own grid origin (lat=90.0,
   lon=−180.0, multiples of 0.25°) so each selected cell's center lands exactly on an ERA5 grid
   node."
3. Rank cells by population descending, keep the minimal prefix covering ≥ `COVERAGE_TARGET`.
4. Write `population_grid_points.csv`: `point_id, lat, lon, population, weight`.

Implementation details worth recording:

- **Memory-conscious aggregation**: pixels are binned row-by-row with `np.bincount` rather than
  building a full `(row × col)` index mesh — "at WorldPop's 100m resolution, Uttarakhand is tens of
  millions of pixels, so a per-pixel meshgrid would be needlessly memory-heavy."
- **Nodata**: `rio_mask(..., nodata=0, filled=True)` then `band[band < 0] = 0.0` — WorldPop's
  negative nodata sentinels are zeroed.
- **Selection**: `cutoff = (cumulative / total >= 0.875).idxmax()`, keeping `df.iloc[:cutoff+1]`.
- **Weights**: renormalised over the **selected** subset, not the state total.
- **Resumability**: cached files above `min_size_bytes` are skipped; the WorldPop download retries
  up to 5 times and resumes with HTTP `Range` requests.
- **Population year**: a single static 2020 snapshot is applied to the whole 2016–2025 study
  period, because "WorldPop doesn't publish a distinct India raster per year at this resolution."
  Declared as "a standard simplifying assumption … not something this script tries to correct for."

### `00b_build_suntimes.py` — sun-event time table

```python
loc = pvlib.location.Location(latitude=row.lat, longitude=row.lon, altitude=0, tz="UTC")
result = loc.get_sun_rise_set_transit(dates, method="spa")
```

`method="spa"` is **pinned explicitly**. `noon` in the output is pvlib's `transit`, i.e. true solar
transit, not clock noon. Output columns: `point_id, date, event, time_utc`.

Resumable: skipped entirely if every current `point_id` already appears in `suntimes.csv`;
`--force` rebuilds.

### `01_download_era5_uttarakhand.py` — ERA5 download

Two CDS requests per month, by ERA5 convention:

| Group | Type | Variables | Hours |
|---|---|---|---|
| `instant` | analysis (AN) | `2m_temperature`, `2m_dewpoint_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `total_cloud_cover`, `surface_pressure` | `INSTANT_HOURS` |
| `accum` | forecast (FC) | `surface_solar_radiation_downwards`, `mean_surface_direct_short_wave_radiation_flux`, `surface_thermal_radiation_downwards`, `total_precipitation` | `ACCUM_HOURS` |

`ACCUM_HOURS = INSTANT_HOURS ∪ {(h − 1) mod 24 for h in INSTANT_HOURS}` — every target hour's
immediate predecessor is downloaded. **Historical rationale, now stale**: this predecessor hour
used to be needed so `deaccumulate()` in Phase 2 could difference against it, under the (wrong)
assumption that `ssrd`/`strd`/`tp` accumulate since the last 00Z/12Z forecast reset.
`02_combine_uttarakhand.py`'s `deaccumulate()` was fixed 2026-09 to return the raw per-step value
directly with no differencing (see `04_PHASE_2_AUDIT.md` Part A.3), so the predecessor hour is
still downloaded here but is no longer used by the fixed logic — harmless dead weight in the
download, not re-triggering a re-download to remove it.

Bounding box: `load_points_bbox(pad=0.5)` — the envelope of the population points padded 0.5°, not
the full state boundary. With the observed point extents this is approximately
`[N 31.125, W 77.375, S 28.375, E 80.625]`.

Download mechanics:

| Item | Value |
|---|---|
| API calls | 240 (10 years × 12 months × 2 var types) |
| Retry | `MAX_RETRIES = 3`, `RETRY_WAIT = 60 s` |
| Corrupt-file threshold | `< 50,000 bytes` → removed and re-downloaded |
| Skip logic | `StatusTracker.is_done(year, month, var_type)` on `status == "OK"`, plus an on-disk size check |
| Status CSV | `timestamp, year, month, var_type, status, filepath, size_mb, note`, flushed after **every** entry |

### `01b_download_nasapower.py` — cross-check download

| Item | Value |
|---|---|
| Parameters | `ALLSKY_SFC_SW_DWN, CLRSKY_SFC_SW_DWN, T2M, RH2M, WS10M` |
| Community / time standard | `RE` / `UTC` |
| Calls | 45 points × 10 years = **450** |
| Output | `data/raw/nasapower/power_{point_id}_{year}.json` |
| Validation | rejects an empty `properties.parameter`; rejects files `< 1000 bytes` |
| Retry / pacing | `MAX_RETRIES = 3`, `RETRY_WAIT = 20 s`, `REQUEST_SLEEP = 1.0 s`, `REQUEST_TIMEOUT = 60 s` |

The **full** hourly cache is kept even though `02` reads only 3 hours/day from it — "only 3 of its
~8760 hours/year get used directly in `02`'s sun-event merge, but the rest isn't wasted."
`02b_build_daily_aggregates.py` re-reads it in full.

### `00_unzip_accum.py` — CDS ZIP-disguised-as-NetCDF fixer

"CDS API v2 sometimes downloads files as .zip even when `download_format: unarchived` is
requested." Detection is by magic bytes (`PK` for ZIP; `CDF` or `\x89HDF` for NetCDF); the fix
extracts the first `.nc` member, verifies it, and moves it over the original path. Scans **both**
`RAW_GRID_DIR` and `RAW_POINTS_DIR`. Idempotent — valid NetCDF reports `[OK]` and is left alone.

---

## Scientific reasoning

**Why population weighting?** The deliverable is a PCM recommendation for domestic solar water
heating. A uniform state grid would give equal weight to uninhabited high-altitude terrain and to
Dehradun. Selecting the minimal set of 0.25° cells covering ≥ 87.5 % of the state's population
makes every recommendation demand-weighted by construction.

**Why sun-event alignment?** Fixed clock hours drift relative to the solar cycle across a 2.25°
longitude span and across a year in which day length varies by roughly four hours. Sampling at
sunrise / transit / sunset guarantees that "noon" always means solar noon at that specific point on
that specific day. `03_plots_raw.py` check B exists to verify this held.

**Why 0.25° and not finer?** Anything finer risks multiple population points snapping to the same
ERA5 cell downstream, which would produce numerically identical readings for supposedly distinct
sampling locations.

---

## Spatial Processing Justification

### ERA5 grid alignment

```python
GRID_RES = 0.25;  ERA5_ORIGIN_LAT = 90.0;  ERA5_ORIGIN_LON = -180.0

lon_cell_idx = floor((x − (−180)) / 0.25)     cell_lon = −180 + (lon_i + 0.5) · 0.25
lat_cell_idx = floor((90 − y)     / 0.25)     cell_lat =   90 − (lat_i + 0.5) · 0.25
```

The stated intent: "This keeps the population→ERA5 mapping 1:1 wherever cells are genuinely
distinct, instead of two nearby population cells silently collapsing onto the same ERA5 node due to
grid misalignment."

**Verified from the artefacts**: every one of the 45 observed point coordinates falls on an
`x.125 / x.375 / x.625 / x.875` value in both axes — exactly the node lattice these formulas
produce. The alignment is real, not merely asserted.

### Boundary handling

`gdf[gdf["NAME_1"] == "Uttarakhand"].geometry.iloc[0]`. If the filter returns empty the script
raises with the full list of available `NAME_1` values — a good failure mode. `.iloc[0]` takes only
the first matching feature; GADM stores each state as a single (possibly multi-part) geometry, so
this is normally correct, but the code does not check whether more than one row matched.

### Selected point set (observed)

Recovered from the 45 marker coordinates and popups embedded in
`data/plots/comprehensive/maps/A2_population_map.html`:

| Metric | Value |
|---|---|
| Points | **45** |
| Point IDs | `UKP_0001` … `UKP_0045`, contiguous, no gaps |
| Latitude range | **28.875 – 30.625 °N** (8 distinct lattice latitudes) |
| Longitude range | **77.875 – 80.125 °E** (10 distinct lattice longitudes) |
| Population covered | **10,475,711** |
| Coverage target | 87.5 % → implied state raster total ≈ 11.97 M |
| Largest cell | `UKP_0001` = 1,061,041 |
| Smallest cell | `UKP_0045` = 85,265 |
| Top-3 share of covered population | 2,950,113 / 10,475,711 = **28.2 %** |

The bounding box is 1.75° × 2.25°, a maximum of 8 × 10 = 80 lattice cells, of which 45 carry enough
population to be selected. Sampling is therefore reasonably dense within the populated part of the
state. The population distribution is strongly top-heavy.

### Nearest-neighbour extraction (applied in Phase 2)

`extract_nearest()` in `02_combine_uttarakhand.py` uses two **independent 1-D `argmin`s** on the
latitude and longitude axes — correct for a regular rectilinear grid, which is ERA5's native
layout. **No bilinear or inverse-distance interpolation.** The chosen node is carried into every
output row as `grid_lat` / `grid_lon`, so the snap is auditable after the fact.

Because `00a` aligned the sampling lattice to the ERA5 lattice, each point should land on its own
distinct ERA5 node. This follows from the alignment but is **not verified anywhere in the
pipeline**; a `groupby(["grid_lat","grid_lon"]).ngroups == 45` check on the combined CSV would
confirm it in one line.

### Elevation handling — RESOLVED (2026-09) via `00c_attach_elevation.py`

**This was previously the pipeline's central spatial limitation, and is now fixed.** `00a` still
writes only `point_id, lat, lon, population, weight`, but a new script,
`00c_attach_elevation.py`, runs after it and attaches a real per-point `elevation_m` column to
`population_grid_points.csv` — downloaded from ERA5's time-invariant geopotential field (`z`) over
the same bounding envelope `01` uses, converted via `elevation_m = z / 9.80665` (WMO standard
gravity). This is a single CDS request (geopotential is time-invariant, not a per-year field),
cached separately under `data/raw/era5/invariant/` so it never touches the sun-event
instant/accum cache. **Observed range across the 45 points: 196.3 m – 2509.6 m.**

Downstream consumers now use it:

| Where | Altitude | Effect |
|---|---|---|
| `00b_build_suntimes.py` | **0 m**, unchanged | sunrise / transit / sunset times |
| `02_combine_uttarakhand.py` | **real per-point `elevation_m`**, `DEFAULT_ALT_M = 1200` kept only as a fallback if the column is missing/NaN for a point | pvlib `Location(altitude=…)` → Ineichen clear-sky and solar position |
| `04b_climate_signature.py` | `row["elevation_m"] = point_df["elevation_m"].iloc[0]` — the real value, **no longer** a `mean(era5_P_atm)/1013.25` proxy | `PCA_BLOCK` member → clustering matrix |

`elevation_m` is also now **written to the combined output rows** (`climate_uttarakhand_points.csv`
gained a column, 36 → 37 raw columns; the preprocessed file gained one too, 89 → 90), so the
assumption is no longer invisible in the data.

One inconsistency remains, now more pronounced in magnitude rather than resolved: `00b` still
computes sun-event times at a flat **0 m** while `02` now uses the *real*, per-point altitude
(196–2510 m) for solar geometry. The gap between the two assumptions is larger than before, but
one side of it (`02`'s) is now physically correct rather than an arbitrary flat guess, and
sunrise/sunset timing is comparatively insensitive to altitude at the minute scale (see the
Temporal section below).

The pre-fix limitation is preserved here for context, since the surrounding docs
(`README_PREPROCESSING.md`, `NEXT_STEPS.md`) still describe it as an open item in their own text:
`README_PREPROCESSING.md` called this "a real limitation here, not a footnote" and `NEXT_STEPS.md`
made an elevation fix one of only two "**Do**" items in an otherwise "don't do this now" list,
suggesting an SRTM tile lookup or a lookup against the GADM/WorldPop rasters `00a` already
downloads. The ERA5-geopotential approach `00c` actually took is a third option not mentioned in
either file, and it is the one now implemented and run.

**A separate, still-open issue that used to be entangled with elevation:** `04`'s physical-bounds
table sets `era5_P_atm ≥ 850 hPa` (≈ 1,450 m in a standard atmosphere) and **37.1 % of pressure
readings (182,899 of 493,155) fall below it** and are NaN'd then imputed — one-sidedly. This bound
issue is **unaffected by the elevation fix** and remains current (confirmed against the live
`qc_report.txt`), but it no longer contaminates the elevation signal in the clustering matrix,
because `elev_proxy`/`elevation_m` is no longer derived from `era5_P_atm` at all — it now comes
directly from `00c`'s real per-point value. See `04_PHASE_2_AUDIT.md` Part C.

### Population weighting — where it is and is not applied

| Stage | Weighted? |
|---|---|
| Sample selection (which 45 cells) | **Yes** — the ≥ 87.5 % cumulative rule |
| `weight` column in `population_grid_points.csv` | **Yes** — renormalised over the selected 45 |
| Download, merge, preprocessing, signature | No — carried as metadata only |
| GMM fit (`05`) | **No** — `X` is the `_z` columns; population is not a sample weight |
| Cluster profiles (`05`) | **Yes** — `np.average(g[col], weights=g["population"])` |
| Recommendation cards (`09`) | **Yes**, inherited from the profiles |

Applied exactly twice — at sample selection and at profile reporting — and deliberately not inside
the clustering fit. That avoids double-weighting, since the point set is already
population-representative by construction.

### Why this spatial approach is appropriate

The deliverable is a **per-regime** PCM recommendation, not a microclimate model. A 0.25° ERA5
cell (~28 km) is coarser than Himalayan valley-scale variation, but the recommendation granularity
is the cluster, not the cell. The limitation to state plainly is that **the 45-point set is
population-representative, not area-representative**: sparsely populated high-Himalaya terrain is
under-sampled relative to its land area, and only 3 of 45 points (3.2 % of covered population) form
the coldest regime.

---

## Temporal Processing Justification (Dates, Times, Sunrise/Sunset)

### Study period

`2016-01-01` through `2025-12-31` inclusive — **3,653 days** (10 × 365 + leap days 2016, 2020,
2024). Hard-coded consistently in `00b`, `01`, `01b`, `02` and `02b`.

Expected `suntimes.csv` rows: 45 × 3,653 × 3 = **493,155**. This matches the observed row count of
`climate_uttarakhand_points.csv` exactly (see `04_PHASE_2_AUDIT.md`).

### UTC as the sole time reference

Every timestamp is UTC: `00b` builds `pd.date_range(..., tz="UTC")`; `01` requests UTC hours; `01b`
sends `"time-standard": "UTC"`; `02`'s `decode_time()` returns tz-naive UTC and then
`tz_localize("UTC")` before comparison; POWER keys are parsed with `format="%Y%m%d%H", utc=True`.

**The only IST conversion in the entire pipeline** is `04_preprocess_uttarakhand.py` step 6:

```python
ist = df["time_utc"] + pd.Timedelta(hours=5, minutes=30)
df["ist_hour_decimal"] = ist.dt.hour + ist.dt.minute / 60 + ist.dt.second / 3600
df["solar_hour_angle"] = (df["ist_hour_decimal"] - 12) * 15
```

Uttarakhand spans ~77.9–80.1° E, so solar noon falls at roughly **06:40–06:50 UTC**. Any figure
shown to a general audience needs an explicit UTC→IST note at presentation time.

> `solar_hour_angle` is derived from **IST clock time**, not true solar time — IST's 82.5° E
> reference meridian is east of the whole state, so this column is a clock-hour-angle offset from
> the true solar hour angle by roughly 9–18 minutes of longitude plus the equation of time. It is
> used only as an engineered feature, never in a physics calculation.

### Sun-event times via pvlib SPA

`method="spa"` is pinned explicitly in `00b`. **Altitude 0 m** is used here, which differs from `02`'s
irradiance geometry — `02` now uses each point's real `elevation_m` (196-2510 m, from
`00c_attach_elevation.py`, fixed 2026-09; a flat 1200 m survives only as a fallback for a point
missing `elevation_m`). `00b` was not touched by that fix and still uses altitude 0 m for its own
sunrise/sunset calculation — sunrise/sunset times are altitude-sensitive at the minute scale, so
this remaining inconsistency between `00b` and `02` is real, though the magnitude is small relative
to the ±1 h `HOUR_MARGIN` and the 3 h match tolerance.

(By contrast, `compute_solar()` in `02` calls `get_solarposition(times)` with **no** `method=`
argument — see `04_PHASE_2_AUDIT.md` Part A.6.)

### Cross-midnight UTC handling

Treated as a real case, not a hypothetical. From `00b`'s docstring:

> **IMPORTANT — cross-midnight UTC dates are real, not a hypothetical edge case:** Uttarakhand's
> sunrise can fall before 00:00 UTC (i.e. on the *previous* UTC calendar date) for eastern points
> in summer — `time_utc` always reflects the true instant of the event; `date` is the nominal
> (pvlib-assigned) calendar date the event belongs to.

`01`'s `circular_hour_window(hours_observed, margin=1)` handles the consequence: it finds the
**largest unobserved circular gap** in the sorted hour set and takes the complement, padded by
`HOUR_MARGIN = 1` with modulo-24 arithmetic. The docstring gives the failure it prevents: "a plain
numeric min/max across hours like {23, 0, 1, 2} would be nonsensical (min=0, max=23 spans the whole
day)."

**The resolved hour lists for the actual run are not available in the source files** — they are
computed at runtime from `suntimes.csv` and no log is committed.

### De-accumulation predecessor logic and the 2016-01-01 edge case — RESOLVED, now historical

**This entire section describes logic that no longer runs.** The original `deaccumulate()`
assumed ERA5's accumulated fields needed `value(h) − value(h−1)` against a reset-hour predecessor,
which motivated downloading every target hour's predecessor in `ACCUM_HOURS`, the 2016-01-01
boundary edge case below, and a `reset_mask = s.index.hour.isin([1, 13])` constant. Inspecting the
raw NetCDF directly (across 2016/2020/2025 files) showed this was the wrong convention for what
this pipeline's CDS/cfgrib delivery actually returns: `ssrd` already arrives as the per-step
(hourly) value, not a since-reset cumulative total — confirmed because the raw field rises and
falls through the day and returns to exactly 0 at night, which is impossible for a
monotonically-accumulating-since-reset series. `deaccumulate()` was fixed 2026-09 to a straight
`clip(lower=0)` pass-through with **no `diff()` and no `reset_mask`** (see
`04_PHASE_2_AUDIT.md` Part A.3 for the full before/after evidence).

**Consequence for the two things this section used to document:**
- The 2016-01-01-has-no-predecessor edge case is now moot — there is nothing to difference against,
  so no row is NaN'd for lacking a predecessor. `01`'s `ACCUM_HOURS` still downloads the extra
  predecessor hour (harmless, just unused) rather than triggering a re-download to remove it.
- The `reset_mask`/hours-{1,13} coupling described here no longer exists in the code at all.

This history is worth keeping in a write-up as an example of an assumption that was plausible,
undocumented-as-verified, and wrong — but any current-state claim should say the fix is in place,
not describe the old diff-based mechanism as active.

### Nearest-in-time matching (the 3-hour rejection window)

`MAX_MATCH_HOURS = 3`, applied independently to the ERA5 series and the NASA POWER series in
Phase 2. **Observed result: zero rows lost** — 493,155 rows written against a theoretical maximum
of 493,155. The tolerance never rejected a match in this run, which is a positive coverage result
but also means it provides no evidence about typical match quality. **The matched timestamp is not
persisted**, so per-row offsets are unauditable from the output.

### Sun-event-aligned vs fixed-clock-hour sampling — the downstream consequence

Because the schema is 3 rows/day rather than 24, every temporal feature in Phase 2 is redefined
over **event occurrences**, not hours. `04_preprocess_uttarakhand.py` leads with this:

> "lag7" = the same sun-event 7 days earlier, not 7 hours earlier.

| Feature family | Window | Real-world meaning |
|---|---|---|
| Hampel filter | ±15 occurrences, centred | ≈ ±15 days at the same sun event |
| Lags | shift 1, 7, 30 occurrences | 1 day / 1 week / 1 month earlier, same event |
| Rolling | trailing 7, 30 occurrences | trailing week / month, same event |
| Deltas | `diff(1)` occurrence | day-over-day change, same event |
| Interpolation | `limit=3` occurrences | gaps up to 3 days, same event |

This is also exactly why `02b_build_daily_aggregates.py` exists: `DTR_proxy = noon − sunrise` is a
lower bound on the true diurnal range because true `Tmax` typically lags solar noon by 1–3 h.

### Seasonal definitions — an internal inconsistency to reconcile

`SEASON_MAP` in `02_combine_uttarakhand.py`:

```
Dec, Jan, Feb  → Winter   (1)
Mar, Apr, May  → Summer   (2)
Jun, Jul, Aug  → Monsoon  (3)          ← JJA, three months
Sep, Oct, Nov  → Retreat  (4)
```

**But `04b_climate_signature.py` computes `monsoon_index` over JJAS — four months:**

```python
jjas = precip[precip.index.month.isin([6, 7, 8, 9])].sum()
row["monsoon_index"] = jjas / total
```

September is in the **Retreat** season by `SEASON_MAP` but is counted in `monsoon_index`, which is
a member of the clustering matrix. Both definitions are individually defensible; they do not match,
and neither is declared authoritative in any source file. A write-up must say which one it means
each time it uses the word "monsoon."

A second, unrelated documentation inconsistency: `03_plots_raw.py`'s docstring describes its
seasonal check as a sanity check against "hot dry Apr-Jun, **NE monsoon Oct-Dec**" — that is not
Uttarakhand's regime. `PREPROCESSING_STEPS.md` describes the correct one for the same plot: "hot
foothill/Terai summer Apr–Jun, **southwest monsoon Jun–Sep**, cold high-altitude winter Dec–Feb."
The plot itself groups by `SEASON_MAP` categories and is unaffected; only the interpretation
guidance in the docstring is wrong.

---

## Literature support

**None present in the source files for Phase 1.** `00b` names "pvlib's SPA algorithm — no manual
equation-of-time code" without a citation; GADM, WorldPop, ERA5 and NASA POWER are named as data
products with their URLs only. No temporal- or spatial-methodology reference appears anywhere in
`era5-uttarakhand/`. See `13_LITERATURE_MAPPING.md` for what must be added before submission.

---

## Validation

| Check | Where | Result |
|---|---|---|
| Boundary filter finds Uttarakhand | `00a`, raises with available `NAME_1` values otherwise | Passed (45 points produced) |
| Downloaded file not corrupt | `01` (`< 50 kB`), `01b` (`< 1 kB`), plus a `properties.parameter` non-empty check | Not independently verifiable — status CSVs are git-ignored |
| ZIP-disguised NetCDF repaired | `00_unzip_accum.py` magic-byte sniff | Not verifiable — no log committed |
| Sun events land at the right time of day | `03_plots_raw.py` check B, in Phase 2 QA | **PASSED** — noon peaks both GHI and T_amb |
| Full point/day/event coverage | implicit in the combined row count | **PASSED** — 493,155 = 45 × 3,653 × 3 exactly |
| POWER cache completeness | `02b`'s printed run summary, quoted in `README_PREPROCESSING.md` | **PASSED** — 45/45 points, 0 skipped, `usable_days = 3653` each, 164,385 point-days |

The last two are the strongest available evidence that both downloads completed: the combined
output reached its full theoretical row count, and `02b` found ≥ 20 of 24 NASA POWER hours on
essentially every day of the 10-year span for every point.

---

## Outputs

| File | Rows | Committed? |
|---|---|---|
| `data/processed/population_grid_points.csv` | 45 | No (git-ignored) |
| `data/processed/suntimes.csv` | 493,155 *(expected)* | No |
| `data/raw/era5/points/era5_UK_points_{yyyy}_{mm}_{instant,accum}.nc` | 240 files *(expected)* | No |
| `data/raw/nasapower/power_{point_id}_{year}.json` | 450 files *(expected)* | No |
| `data/raw/era5/download_status_points.csv` | — | No |
| `data/raw/nasapower/download_status_power.csv` | — | No |
| `data/raw/population/ind_ppp_2020_UNadj.tif`, `data/raw/boundary/gadm41_IND_1.json` | — | No |

---

## Dependencies

`geopandas`, `rasterio`, `requests` (`00a` only); `pvlib`, `pandas` (`00b`); `cdsapi` (`01`);
`requests` (`01b`); standard library only (`00_unzip_accum.py`).

---

## Problems / risks

1. **Two inconsistent altitude assumptions — now one flat and one real.** `00b` still computes
   sun-event times at a flat 0 m; `02` now computes solar geometry at the real per-point
   `elevation_m` (196–2510 m) from `00c_attach_elevation.py` instead of a flat 1200 m default.
   `00b` does not acknowledge `02`'s value, but `02`'s side of the inconsistency is no longer an
   arbitrary guess.
2. **No per-point elevation — RESOLVED (2026-09).** `00c_attach_elevation.py` now attaches a real
   per-point `elevation_m` (from ERA5's invariant geopotential field) to
   `population_grid_points.csv`. It feeds the Ineichen clear-sky model in `02` and replaces the old
   `elev_proxy` pressure-ratio proxy in `04b_climate_signature.py`. The separate 850 hPa physical
   bound that destroys 37 % of the `era5_P_atm` column in Phase 2 is a **different, still-open**
   issue — it no longer contaminates the elevation signal (which comes from `00c` now, not from
   pressure), but it is unresolved in its own right. See `04_PHASE_2_AUDIT.md` Part C.
3. **Download completeness is not independently verifiable from the repository.** Both status CSVs
   are git-ignored and no run log is committed; the 493,155-row combined output is strong indirect
   evidence but there is no committed per-file count.
4. **The 45-point set is population-representative, not area-representative** — say so on any
   spatial map.
5. **Static 2020 population** applied to a 2016–2025 period — documented, not corrected.
6. **`config.py` carries dead paths** (`CLIMATE_COMBINED_FILE`, `PROCESSED_NAMED_DIR`,
   `PROCESSED_GRID_DIR`) that no current script writes.
7. **The `monsoon_index` JJAS vs `SEASON_MAP` JJA mismatch** is unreconciled, and `monsoon_index`
   is in the clustering matrix.
8. **`03_plots_raw.py`'s docstring cites the wrong regional climatology** for its seasonal check.

---

## Status

**COMPLETE.** 45 population-weighted points covering 10,475,711 people (87.5 % target), 10 years of
ERA5 and NASA POWER at sun-event-aligned instants, with full point/day/event coverage confirmed
downstream. The design decisions (population weighting, ERA5-lattice alignment, sun-event
alignment, circular hour windows) are sound and well documented in-code. The per-point elevation
gap is now **resolved** (`00c_attach_elevation.py`, 196–2510 m real values); the remaining open
item is the residual 0 m vs. real-elevation inconsistency between `00b` and `02`, which is smaller
in practical consequence now that one side of it is physically grounded.


---

# Source File 4: 04_PHASE_2_AUDIT.md
Source: `docs/uttarakhand/04_PHASE_2_AUDIT.md`

# 04 — Phase 2 Audit: Combine, Cross-Source Validation, and Quality Control

> **Superseded (2026-12-24):** parts of this dated audit describe older code: `deaccumulate()` is now a pass-through (no first differences), and `04b` now maps ERA5 `RH_mean`/`wind_mean` to Tier-2 values through `CANON_MAP`.

**Scripts**: `02_combine_uttarakhand.py`, `02b_build_daily_aggregates.py`, `03_plots_raw.py`,
`03b_interactive_raw_qa.py`, `04_preprocess_uttarakhand.py`, `04c_postprocess_plots.py`,
`04c_interactive_postprocess_qc.py`

**Status**: **COMPLETE.** `climate_uttarakhand_points.csv` is confirmed at **493,155 rows**;
`uttarakhand_cleaned_physical.csv` at **489,105 rows × 90 columns** with zero residual missing
values.

This file contains everything Phase 2: the merge, the Tier-2 daily-integral repair, the ERA5
de-accumulation analysis, solar geometry and derived variables, the cross-source validation result,
and the 13-step quality-control sequence.

---

# PART A — Combine and Cross-Source Validation

## A.1 Purpose

Merge two independent climate products at the same 45 points and the same sun-event instants, then
repair the one thing a 3-samples-per-day schema cannot express: true daily integrals.

## A.2 Inputs

```
data/raw/era5/points/era5_UK_points_{year}_{month}_{instant,accum}.nc
data/raw/nasapower/power_{point_id}_{year}.json
data/processed/population_grid_points.csv
data/processed/suntimes.csv
```

## A.3 Processing

### ERA5 Accumulated Fields & De-accumulation — the load-bearing assumption

```python
def deaccumulate(s):
    """
    ERA5 hourly reanalysis: accumulated values reset every 12 h.
    Resets happen at hours 1 and 13 UTC (start of each forecast run).
    diff() gives increments between consecutive downloaded hours; at reset
    hours the raw value is used directly since there's no valid predecessor.
    """
    s = pd.Series(np.asarray(s, dtype=float), index=s.index).copy()
    diff = s.diff()
    reset_mask = s.index.hour.isin([1, 13])
    diff[reset_mask] = s[reset_mask]
    return diff.clip(lower=0)
```

Applied to three fields:

```python
df["GHI"]           = (deaccumulate(df["ssrd"]) / 3600).clip(0)
df["LW_down"]       = (deaccumulate(df["strd"]) / 3600).clip(0)
df["precipitation"] = (deaccumulate(df["tp"])   * 1000).clip(0)
```

**The stated model.** The docstrings in `01_download_era5_uttarakhand.py` and in `deaccumulate()`
assume the MARS convention: `ssrd` is cumulative since the last forecast reset (00 Z or 12 Z), so
the true one-hour flux is `value(h) − value(h−1)`, except at h ∈ {1, 13} where the raw value *is*
the first hour of a new cycle. The special case is argued as mathematically required, not an
optimisation: "hour 13's predecessor (hour 12) belongs to a *different* 12-hour accumulation cycle,
so diffing against it would produce garbage."

`avg_sdirswrf` **bypasses `deaccumulate()` entirely** — only `clip(0)` — consistent with it being a
mean-rate field.

**This assumption is not verified anywhere in `era5-uttarakhand/`, and three independent committed
artefacts indicate the resulting `era5_GHI` is far below physical expectation.**

#### Evidence 1 — raw event profile, before any cleaning

`data/plots/raw/B_event_profile.png` (from `03_plots_raw.py`, run directly on the merged CSV):

| Sun event | Mean `era5_GHI` (W/m²) | Mean `era5_T_amb` (°C) |
|---|---|---|
| sunrise | ≈ 1 | ≈ 15.3 |
| **noon** | **≈ 61** | ≈ 22.8 |
| sunset | ≈ 19 | ≈ 21.7 |

The **timezone check passes** — noon is the peak, which is exactly what check B exists to verify.
But a mean solar-noon GHI of ≈ 61 W/m² at 28.9–30.6 °N is roughly an order of magnitude below any
clear-sky-plus-cloud climatology.

> **RESOLVED (2026-09).** This anomaly is fixed — see "What can and cannot be concluded" below for
> the confirmed mechanism and the corrected numbers throughout this section. Noon `era5_GHI` now
> averages **≈ 685 W/m²** (was ≈ 61); the whole-file mean is **240.5 W/m²**, max **1101.0 W/m²**
> (was mean 21.03, max 702.74). The historical numbers in this section are kept as the audit trail
> that correctly diagnosed the bug — only the diagnosis is what changed status, not the numbers
> themselves at the time they were recorded.

#### Evidence 2 — cross-source disagreement, with two clean controls

`data/plots/raw/C_era5_vs_power_stats.csv`, computed over every row. **The table below is the
pre-fix record** (before the 2026-09 `deaccumulate()` fix described further down). The committed
CSV has since been regenerated and now reads GHI MBE **+4.246 W/m², RMSE 92.362, r = 0.9608** and
clear-sky GHI +5.625 / 65.362 / 0.9929; the T_amb, RHum and wind rows are unchanged.

| Variable | n | MBE (ERA5 − POWER) | RMSE | Pearson *r* |
|---|---|---|---|---|
| **GHI (W/m²)** | 493,155 | **−211.406** | **369.323** | **0.4321** |
| Clear-sky GHI (W/m²) | 493,155 | +5.314 | 66.360 | **0.9923** |
| T_amb (°C) | 492,936 | −0.089 | 3.695 | 0.9020 |
| RHum (%) | 493,155 | +11.383 | 20.362 | 0.7399 |
| Wind speed (m/s) | 493,155 | −1.141 | 1.703 | 0.5396 |

The diagnostic value is in the **contrast between rows 1 and 2**. `era5_GHI_clearsky` is not an
ERA5 field at all — it is pvlib's Ineichen model evaluated locally at the same coordinates, the
same instants and `altitude = 1200 m` — and it agrees with NASA POWER's independently modelled
clear-sky product to within **+5.3 W/m² at r = 0.9923**. The coordinates, the sun-event time
matching, the nearest-hour lookup, the ERA5 grid snapping and the altitude assumption's effect on
the clear-sky model are therefore **all confirmed correct**. `era5_T_amb`, an instantaneous field
that never touches `deaccumulate()`, agrees to within 0.09 °C at r = 0.902.

Only the **all-sky ERA5 GHI** — the one solar quantity that passes through `deaccumulate()` —
disagrees, and it disagrees by −211 W/m² at r = 0.432. MBE −211.4 W/m² is ten times ERA5's own
whole-file mean of 21.03 W/m². An r of 0.432 says the two series differ in *shape*, not merely by
an offset.

#### Evidence 3 — downstream magnitudes

- Cleaned whole-file `era5_GHI`: mean **21.03 W/m²**, std 37.94, max **702.74 W/m²**.
- Per-cluster noon `GHI_mean`: **≈ 44.5 – 55.1 W/m²**.
- Per-cluster `GHI_daily_kWh_proxy` (half-sine daily integral from noon GHI):
  **≈ 0.33 – 0.43 kWh/m²/day**, against a physically expected several kWh/m²/day.

#### Evidence 4 — a second fingerprint on the other de-accumulated field

`era5_LW_down` = `deaccumulate(strd)/3600`. `04`'s physical bound is `[50, 600]` W/m², and
`data/plots/post_preprocess/C_qc_flag_counts.csv` records **363,525 values (73.7 % of all rows)**
below it. A 50 W/m² floor is far below any plausible surface downwelling longwave value — clear
cold nights are still ~150–250 W/m² — so values falling under it is itself evidence that this
column is depressed in the same way `era5_GHI` is.

#### What can and cannot be concluded — RESOLVED (2026-09), mechanism confirmed

**This audit's own prescribed verification was carried out, and it settled the question exactly as
this section anticipated.** Opening the actual `data/raw/era5/points/*_accum.nc` files (across
2016, 2020, and 2025 to rule out a one-off) showed raw `ssrd` values that **rise then fall smoothly
across the day and return to exactly 0 at night** — a value accumulating since a 00Z/12Z reset can
only ever increase until the next reset, so this pattern is only possible if the CDS/cfgrib pipeline
is already delivering **per-hour (per-step) values**, not cumulative-since-reset ones. `diff()` was
therefore computing a "delta of hourly totals" instead of the hourly totals themselves — exactly the
"per-hour accumulation, diff() wrong" branch this section flagged as the untested possibility.

**Fix:** `deaccumulate()` now returns the raw per-step value directly (clipped at 0), with no
differencing — precisely the fix this section's own "Recommended verification" paragraph predicted.

**Confirmed via the same cross-source check this section already ran:** GHI cross-source agreement
went from MBE −211.4 W/m² (recorded above; a slightly earlier run than the −602/-0.03 figures cited
elsewhere in this documentation set from a subsequent run) to **MBE +19.6 W/m², r = 0.759** — every
non-accumulated field's agreement (T_amb, clear-sky GHI) was and remains unaffected, confirming the
bug was isolated to the accumulated fields (`ssrd`/`strd`/`tp`) as this section already deduced.
`era5_LW_down`'s Evidence-4 fingerprint (73.7% of rows below the 50 W/m² physical floor) is also
resolved post-fix — it no longer appears in `C_qc_flag_counts.csv` at all.

The original **"Can be concluded" / "Cannot be concluded" bullets below are kept as a record of what
this audit correctly established before the mechanism was confirmed:**

**Established from `era5-uttarakhand/` alone (still true):**
- `era5_GHI` disagreed with NASA POWER by MBE −211.4 W/m² at r = 0.432 (pre-fix), while every
  non-accumulated and locally-computed field agreed well.
- The anomaly was present in the **raw** merged data, so it originated in
  `02_combine_uttarakhand.py` or upstream — **not** in `04_preprocess_uttarakhand.py`.
- The only transformation applied to `ssrd` and `strd` but not to the agreeing fields was
  `deaccumulate()`.
- The pipeline **detected** the disagreement and had **not yet acted on it** at the time this was
  written (`03b_agreement_analysis.py`'s decision branch was `MANUAL_REVIEW` before the fix; it is
  `QUANTILE_MAP` now).

**Was flagged as unable to be concluded without opening the raw NetCDF (now resolved):** the exact
mechanism, confirmed above.

### `02_combine_uttarakhand.py` — the merge/physics script

Four steps, from the docstring:

1. Per point: nearest-neighbour snap to the ERA5 grid, concatenate the full instant+accum hourly
   series across all years, de-accumulate, compute solar geometry.
2. For each `(point_id, date, event)` row in `suntimes.csv`, pick the ERA5 hourly value nearest in
   time to that event's exact UTC timestamp.
3. Same nearest-hour lookup against that point's cached NASA POWER hourly series.
4. Merge into one row per point/date/event and stream-write the output CSV.

Configuration:

```python
DEFAULT_ALT_M   = 1200    # RESOLVED (2026-09): no longer used for every point. Now a fallback
                           # only, for a point missing elevation_m — 00c_attach_elevation.py
                           # attaches real per-point elevation (196-2510 m) from ERA5 geopotential.
MAX_MATCH_HOURS = 3       # reject a nearest-hour match farther than 3 h from the event
```

**NetCDF handling.** `open_nc()` tries engines `netcdf4` → `scipy` → `h5netcdf`, then falls back to
`mask_and_scale=False, decode_cf=False, decode_times=False` ("Python 3.14 safe"). `safe_values()`
re-applies CF `scale_factor` / `add_offset` / `_FillValue` manually when that fallback was used.
`decode_time()` handles both `valid_time` and `time` coordinates.

**Unit conversions:**

| ERA5 field | Raw unit | Operation | Output |
|---|---|---|---|
| `ssrd` | J/m² (accum) | `deaccumulate() / 3600` | `era5_GHI` (W/m²) |
| `strd` | J/m² (accum) | `deaccumulate() / 3600` | `era5_LW_down` (W/m²) |
| `tp` | m (accum) | `deaccumulate() × 1000` | `era5_precipitation` (mm) |
| `t2m`, `d2m` | K | `− 273.15` | `era5_T_amb`, `era5_T_dew` (°C) |
| `t2m` + `d2m` | — | Magnus, clipped 0–100 | `era5_RHum` (%) |
| `u10`, `v10` | m/s | `√(u²+v²)`, `(deg(atan2(u,v))+360) mod 360` | `era5_W_spd`, `era5_W_dir` |
| `sp` | Pa | `/ 100` | `era5_P_atm` (hPa) |
| `tcc` | 0–1 | pass-through | `era5_cloud_cover` |
| `msdwswrf`/`fdir`/`msdrswrf` | see A.7 | `clip(0)` only | `avg_sdirswrf` → `era5_DNI` |

**In-script bounds applied before Phase 2 QC ever sees the data:**

| Rule | Note |
|---|---|
| `GHI < 0 → 0` | redundant with `deaccumulate`'s own clip |
| `GHI > 1400 → NaN` | never fires — observed max is 702.74 |
| `T_amb < −5 → NaN`, `T_amb > 60 → NaN` | **narrower than `04`'s `BOUNDS` (−30…55 °C)** |
| `RHum.clip(0, 100)` | silent clip |

The `T_amb < −5 °C` cut is Uttarakhand-relevant: sub-−5 °C high-altitude winter sunrise
temperatures are physically real for this state and are discarded at the merge step, **before any
QC accounting sees them**. The cleaned file's `era5_T_amb` minimum is exactly **−5.00 °C** — the
fingerprint of this rule.

**Temporal matching.** `nearest_row()` rejects any match farther than 3 h and is applied
independently to each source; a row is written if *either* matched. **The actually-matched
timestamp is not persisted** — only the requested `time_utc` — so per-row match quality is
unauditable from the output.

### `02b_build_daily_aggregates.py` — Tier-2 daily integrals (NASA POWER only)

The docstring is explicit that this is not optional polish:

> `climate_uttarakhand_points.csv` keeps only 3 rows/day … Several signature indices genuinely
> cannot be computed from three instantaneous samples: the true daily GHI energy integral, the
> true diurnal temperature range (Tmax-Tmin, not noon-sunrise), heating/cooling degree-days from a
> true daily mean, cloudy-day fraction, and the longest consecutive-cloudy-day run.

`README_PREPROCESSING.md` calls it "the single most important gap identified in plan v3.0 (Section
4.3, 'the repair that cannot be skipped')."

**Cost: zero new downloads.** It re-reads the full hourly POWER cache `01b` already wrote.

```python
KT_CLOUDY_THRESHOLD = 0.35     # same threshold 04b uses for CCI/cloudy_frac
MIN_HOURS_PER_DAY   = 20       # else the day is dropped, not averaged short
```

Daily outputs: `GHI_daily_kWh`, `GHIcs_daily_kWh`, `kt_daily` (clipped [0, 1.5], guarded at
`GHIcs > 0.05`), `Ta_mean_true`/`Ta_max_true`/`Ta_min_true`, **`DTR_true` = true Tmax − Tmin**,
`RH_mean_true`, `wind_mean_true`.

Point-level Tier-2 outputs: `n_days_used`, `GHI_daily_kWh_mean`, `kt_daily_mean`, `kt_daily_std`,
`SAI_true`, `cloudy_frac_true`, `CCI_true`, `DTR_true_mean`, `Ta_mean_true`, `Ta_p95_true`,
`Ta_p05_true`, `HDD18_true`, `CDD24_true`, `RH_mean_true`, `wind_mean_true`, `seasonality_true`.

Two details for a methodology write-up:

- **`Ta_p95_true` / `Ta_p05_true` are percentiles of the daily *mean* temperature**, not of the
  true daily maxima/minima — even though `Ta_max_true`/`Ta_min_true` are already computed in the
  daily table. They are therefore not "design-day extremes" in the usual sense.
- **`CCI_true` is a run length in days**, not an index on [0, 1] — the longest consecutive cloudy
  run, via a shift-cumsum run-ID and `transform("sum")`.

**Recorded run result**, quoted in `README_PREPROCESSING.md` from the author's own terminal output:

> **Confirmed run**: `Points: 45`, all 45 processed with 0 skipped, `usable_days=3653` for every
> sampled point shown in the log, `164,385` total point-days aggregated.

45 × 3,653 = 164,385 exactly. The ≥ 20-of-24-hours threshold excluded **no** days — "a good sign —
it means the … threshold this script uses wasn't a real bottleneck for your NASA POWER data."

**Stated limitation**: `01b`'s `POWER_PARAMETERS` never included `PRECTOTCORR`, so `monsoon_index`
is **not** upgraded to a true Tier-2 index and remains an ERA5 3×/day precipitation-fraction proxy
permanently. The docstring gives the one-line fix and flags it as "optional, not required for
Objective 1 to stand up." `NEXT_STEPS.md` explicitly instructs *not* to fix it now.

### `03_plots_raw.py` / `03b_interactive_raw_qa.py` — raw QA, before any cleaning

Read-only, run directly on `02`'s output. Six checks, mapped to plan Table 9:

| Check | Purpose | Output |
|---|---|---|
| A | Point map — is the sample actually population-weighted and covering the state? | `A_point_map.png` / `.html` |
| B | Event profile — **Table 9 check #2 (timezone)**: GHI/T_amb must peak at "noon" | `B_event_profile.png` / `.html` |
| C | ERA5 vs NASA POWER — **Table 9 check #7**: MBE/RMSE/*r* per variable | `C_era5_vs_power.png` / `.html` **+ `C_era5_vs_power_stats.csv`** |
| D | Missing-data heatmap per point × variable | `D_missing_heatmap.png` / `.html` |
| E | Seasonal boxplots against known climatology | `E_seasonal_boxplots.png` / `.html` |
| F | Multi-year trend — a step-change in one year would flag a download/unit bug | `F_yearly_trend.png` / `.html` |

All twelve outputs are committed. `C_era5_vs_power_stats.csv` is committed in both the static and
interactive variants with identical values, confirming both scripts ran on the same data.

## A.4 Code mapping

| Concern | Function / constant | File |
|---|---|---|
| NetCDF opening with engine fallbacks | `open_nc()`, `safe_values()`, `decode_time()` | `02` |
| Spatial snapping | `extract_nearest()` | `02` |
| Kelvin → °C | `kelvin_to_c()` | `02` |
| Relative humidity | `compute_rh()` (Magnus, a = 17.625, b = 243.04) | `02` |
| Accumulated → flux | `deaccumulate()` | `02` |
| Solar geometry | `compute_solar()` | `02` |
| Unit conversions + in-script bounds | `apply_unit_conversions()` | `02` |
| POWER cache load, `-999 → NaN` | `load_power_series()` | `02` |
| Nearest-in-time match | `nearest_row()`, `MAX_MATCH_HOURS = 3` | `02` |
| Per-point orchestration | `process_point_era5()`, `process_point()` | `02` |
| Daily integrals | `daily_from_hourly()` | `02b` |
| Point-level Tier 2 | `build_tier2_row()` | `02b` |

## A.5 Temporal Processing in the Merge

`nearest_row()` is applied independently to the ERA5 series and the POWER series with a 3-hour
rejection window. **Observed: zero rows lost** — the output has exactly 493,155 rows against a
theoretical maximum of 45 × 3,653 × 3 = 493,155. No `(point, date, event)` combination failed to
find both an ERA5 and a POWER reading within 3 hours across all 45 points and all 3,653 days.

That is a genuinely good coverage result. It also means the tolerance was never exercised as a
filter, so it provides no evidence about *typical* match quality — and because the matched
timestamp is not written, the offsets cannot be recovered. **A low-cost fix**: persist
`era5_matched_time_utc` and `power_matched_time_utc` alongside the requested `time_utc`.

Rows with a valid `era5_T_amb` are 492,936, i.e. **219 rows (0.044 %)** lost `era5_T_amb` to the
`< −5 °C` / `> 60 °C` cut or to a missing match.

Duplicate handling: `df[~df.index.duplicated(keep="first")]` is applied to the instant frame, the
accum frame, the joined frame, and the POWER frame — four separate de-duplications before any row
is written.

## A.6 Solar Geometry (why it's computed this way)

```python
def compute_solar(df, lat, lon, alt):
    loc = pvlib.location.Location(latitude=lat, longitude=lon, altitude=alt, tz="UTC")
    sp = loc.get_solarposition(times)                    # no explicit method=
    cs = loc.get_clearsky(times, model="ineichen")
    df["SZA"], df["solar_azimuth"] = sp["zenith"], sp["azimuth"]
    df["ETR"]          = pvlib.irradiance.get_extra_radiation(times)
    df["GHI_clearsky"] = cs["ghi"]
    ...
```

**Solar-position method is not pinned.** `get_solarposition(times)` relies on the installed pvlib
version's default, whereas `00b_build_suntimes.py` *does* pin `method="spa"`. This is an
inconsistency inside one pipeline and a reproducibility gap: a pvlib version change could shift
`SZA`, `solar_azimuth`, `is_daytime`, and the `SZA ≥ 90` night-masking threshold in `04`'s step 2.
Pinning `method="spa"` in `compute_solar()` closes it at zero analytical cost.

**Clear-sky model: Ineichen with pvlib's default Linke-turbidity climatology**, no site-specific
turbidity. This choice is **independently validated by the pipeline's own statistics** — see the
+5.3 W/m² / r = 0.9923 result in A.3, which is the pipeline's strongest positive finding.

*Uttarakhand caveat:* the default Linke climatology is a coarse global lookup, and this state's
aerosol environment is strongly elevation-dependent — Indo-Gangetic-plain haze in the foothills
versus clean air above the boundary layer — while one climatological turbidity value is applied to
all 45 points regardless of elevation (this part of the caveat still stands; Linke turbidity itself
was not changed by the elevation fix below). The r = 0.9923 agreement is against another *model*, so
it confirms mutual consistency rather than absolute accuracy.

**Altitude — RESOLVED (2026-09), was 1200 m for all 45 points.** `00c_attach_elevation.py` now
attaches each point's real elevation (196-2510 m, from ERA5's time-invariant geopotential field) to
`population_grid_points.csv`, and `compute_solar()` uses it per point (the flat 1200 m survives only
as a fallback if `elevation_m` is missing for a point). A Terai point at ~200 m and a hill point at
~2500 m now receive genuinely different clear-sky curves. The value **is** written to the output
rows now, as the `elevation_m` column — the old "invisible in the data" observation no longer
applies.

**Night-time handling and division-by-zero protection:**

| Guard | Rule |
|---|---|
| Clear-sky floor | `CSI = 0` wherever `GHI_clearsky ≤ 10 W/m²` |
| CSI ceiling | `clip(0, 1.5)` |
| Zenith clip for DNI division | `cos_z = cos(radians(SZA.clip(0, 89.9)))` — **only** for the DNI/DHI arithmetic; the unclipped `SZA` is what is written |
| Fallback DNI guard | `np.where(cos_z > 0.05, GHI/cos_z, 0)` |
| Night masking (in `04`) | all five solar fields forced to `0.0` where `era5_SZA ≥ 90°` |

A `CSI` of exactly 0 is **three-way ambiguous** in the output: true darkness, clear-sky below the
10 W/m² floor, or night-masked in `04`.

`04`'s night-masking rationale is schema-specific and well reasoned: "even though every row IS a
sun-event, the NEAREST-HOUR match … can land a few hours off true sun position (see 02_combine's
`MAX_MATCH_HOURS=3`), so a 'sunrise' row can occasionally have SZA > 90."

**`ETR` is computed and discarded** — it is not in `ERA5_OUTPUT_VARS`, so it never reaches the
combined CSV and no downstream script uses it.

**Latitude context** (arithmetic, not stated in the source files): the 45 points span
28.875–30.625 °N, so solar-noon zenith ranges from ~6–8° at the June solstice to ~52–54° at the
December solstice, and day length swings from ~10 h to ~14 h. `04b`'s half-sine daily-integral
proxy uses the actual `sunset − sunrise` interval rather than a nominal 12 h, which is the right
choice for a swing that large.

## A.7 Solar-Derived Variables (construction & assumptions)

### GHI

`GHI = deaccumulate(ssrd)/3600`, clipped ≥ 0, `> 1400 → NaN`. The pipeline's most consequential
derived variable — it feeds `CSI`, `DHI`, `cloud_opacity` and every Tier-1 solar signature index.
Observed magnitudes and the anomaly analysis are in A.3.

The `> 1400 → NaN` guard never fires: the observed maximum across 493,155 rows is 702.74 W/m².

### DNI — two-branch derivation

```python
if "avg_sdirswrf" in df.columns:
    df["DNI"] = df["avg_sdirswrf"].clip(0, 1400)                              # primary
else:
    df["DNI"] = np.where(cos_z > 0.05, df["GHI"] / cos_z, 0).clip(0, 1400)    # fallback
```

**Branch 1 (primary) — and its unit-consistency caveat.** `avg_sdirswrf` is set upstream by a
three-name matcher:

```python
fdir_col = next((c for c in df.columns if c in ("msdwswrf", "fdir", "msdrswrf")), None)
if fdir_col:
    df["avg_sdirswrf"] = df[fdir_col].astype(float).clip(0)
```

| Short name | ERA5 convention | Correct handling | What the code does |
|---|---|---|---|
| `msdwswrf` | mean-rate, W/m² | pass through | `clip(0)` ✓ |
| `msdrswrf` | mean-rate, W/m² | pass through | `clip(0)` ✓ |
| `fdir` | accumulated, J/m² | `/3600` | `clip(0)` ✗ — **would over-estimate by 3600×** |

`01_download_era5_uttarakhand.py` requests `mean_surface_direct_short_wave_radiation_flux`, which
maps to `msdwswrf` — a mean-rate field — so the no-conversion branch is almost certainly correct in
practice. **This audit could not verify the actual short name present**, because the NetCDF files
are git-ignored. Before presenting DNI as unit-validated, open one `*_accum.nc` and inspect
`ds.data_vars`.

**Branch 2 (fallback) — explicitly NOT a decomposition model.** `DNI = GHI / cos(SZA)` assumes a
zero diffuse component; it attributes all global horizontal irradiance to the beam. In cloudy
conditions it would over-estimate DNI substantially, and near the horizon it is numerically
unstable (hence the `cos_z > 0.05` guard). It should only execute if the ERA5 direct field is
absent, which `01` requests in every accum call — but **the pipeline does not record which branch
ran**, so this cannot be confirmed from the outputs.

Correct framing for a write-up: "DNI taken from ERA5's mean direct short-wave radiation flux where
available; a `GHI/cos(SZA)` closure fallback exists but is not expected to have been used" — not a
claim of decomposition-model provenance.

### DHI — closure residual

```python
df["DHI"] = (df["GHI"] - df["DNI"] * cos_z).clip(0)
```

**Not independently derived.** The closure equation `GHI = DNI·cos(SZA) + DHI` is satisfied *by
construction*, so agreement with it is evidence of nothing, and any error in GHI or DNI propagates
entirely into DHI. Before the 2026-09 deaccumulation fix GHI was anomalously low while DNI came from a
separate un-deaccumulated field, so the residual was frequently negative and clipped to zero. `04`'s `BOUNDS` records **no**
`era5_DHI` flags, consistent with the column being dominated by clipped zeros.

**`DHI` is not used by `04b_climate_signature.py`.** Its only appearance downstream is in `04`'s
correlation and VIF reports. It should not be presented as a measured or modelled diffuse quantity.

### Clearness index (CSI / kt)

`CSI = GHI / GHI_clearsky` clipped [0, 1.5], forced to 0 below a 10 W/m² clear-sky floor and again
where `SZA ≥ 90°`.

Before the 2026-09 fix GHI was anomalously low while `GHI_clearsky` was validated as correct, so **`era5_CSI` was
correspondingly depressed**, and with it `kt_mean_proxy`, `kt_std_proxy`, `cloudy_frac_proxy`,
`CCI_proxy`, `SAI_proxy` and `era5_cloud_opacity`.

**The two-tier design contains this.** The canonical `kt_mean`, `kt_std`, `SAI`, `cloudy_frac`,
`CCI` and `GHI_daily_kWh` columns that reach the clustering matrix come from **NASA POWER via
`02b`**, and all the `_proxy` variants are excluded from the clustering matrix by `04b`'s suffix
rule. This is a real architectural benefit of the Tier-2 repair and should be reported as such.

**The one exception is `GHI_mean`** (mean noon `era5_GHI`), which carries no `_proxy` suffix and has
no Tier-2 override, so before the fix it entered the clustering matrix carrying the anomaly. Since the
2026-09 `deaccumulate()` fix it carries correct-magnitude ERA5 noon GHI.

### Cloud cover, precipitation, longwave

| Variable | Derivation | Bound in `04` | Flags |
|---|---|---|---|
| `era5_cloud_cover` | `tcc` pass-through | [0, 1] | 0 |
| `era5_precipitation` | `deaccumulate(tp) × 1000` mm | [0, 200] | 0 |
| `era5_LW_down` | `deaccumulate(strd)/3600` | **[50, 600]** | **0 since the 2026-09 fix** (was 363,525 / 73.7 % pre-fix) |

Cleaned `era5_precipitation`: mean **0.19 mm**, std 0.80, max **63.91 mm** (post-fix; was 0.08 / 0.44 /
45.85 before the 2026-09 `deaccumulate()` fix) — per-instant values at three sun-event samples per
day, not daily totals. It passes through the same (now fixed) `deaccumulate()`; its only downstream use is `monsoon_index`, a **ratio** in
which a uniform multiplicative error would cancel (a non-uniform one would not).

`era5_LW_down` is not used by `04b`; its impact is limited to the correlation/VIF reports. Its
pre-fix 73.7 % bound violation was the second independent fingerprint of the de-accumulation
problem; it has no flags since the fix.

### Physical bounds applied to derived solar variables

| Variable | Bound | Where | Flags observed |
|---|---|---|---|
| `GHI` | `<0 → 0`; `>1400 → NaN` | `02` | not counted |
| `GHI`, `DNI`, `GHI_clearsky` | `[0, 1400]` | `04` | 0 each |
| `DHI` | `[0, 900]` | `04` | 0 |
| `CSI` | `[0, 1.5]` | `04` | 0 |
| `LW_down` | `[50, 600]` | `04` | **0** (was 363,525 pre-fix) |
| all five solar fields | forced `0.0` where `SZA ≥ 90°` | `04` | logged to `qc_report.txt`, not committed |

Not one of the five directly-solar columns triggered a physical-bounds flag. Before the 2026-09 fix
that was because the values were too small; since the fix the cleaned `era5_GHI` reaches 1,101 W/m²
and still sits inside its [0, 1400] bound.

## A.8 Cross-Source Validation Decision — RESOLVED (2026-09): a decision now exists, but it is still never applied to the pipeline's data

**This section used to say no dedicated agreement-analysis script or decision file existed at
all. That is no longer true** — `03b_agreement_analysis.py` was added and has been run; see
`00_MASTER_OVERVIEW.md` and the "What can and cannot be concluded" note in A.3. Since 2026-12-29 the
mapping is also applied to the cleaned data, by step 2b of `04_preprocess_uttarakhand.py`.

| Component | Status in `era5-uttarakhand/` |
|---|---|
| Cross-source statistics computed | **Yes** — `03` check C and its interactive twin |
| Statistics persisted | **Yes** — `C_era5_vs_power_stats.csv`, committed in both variants |
| Dedicated agreement-analysis script | **Yes** — `03b_agreement_analysis.py`, run |
| Bias decision file | **Yes** — `outputs/bias_decision_uttarakhand.txt` (committed): `GHI noon: n=164,385  MBE=19.55 W/m²  r=0.7586`, `DECISION: QUANTILE_MAP`, plus a per-season before/after quantile-mapping table (Winter/Summer/Monsoon/Retreat) |
| Threshold-based decision logic | **Yes** — `03b_agreement_analysis.py`'s `CORR_GOOD=0.90`, `CORR_SEVERE=0.70`, `MBE_SMALL_FRAC=0.05` drive the BACKBONE/QUANTILE_MAP/MANUAL_REVIEW branch choice |
| Bias-correction / quantile-mapping step actually applied inside `04` | **Yes (since 2026-12-29).** Step 2b maps daytime `era5_GHI` onto NASA POWER per season and recomputes `era5_CSI`, the same code as Tamil Nadu. It refits the mapping itself rather than reading `bias_decision_uttarakhand.txt`. |

**What the pipeline says it will do**, in three separate places:

`03_plots_raw.py`'s docstring: "quantifies exactly how much the two sources disagree, per variable,
**before you decide how (or whether) to bias-correct in 04.**"

`README.md`'s run-order block: "STOP AND LOOK at 03's output before continuing. … **check C: large
ERA5-vs-POWER MBE is expected and gets addressed in 04**."

`README_PREPROCESSING.md`: "If B shows noon isn't the peak, or C shows a large systematic MBE,
**stop and fix that before running `04`** — these are exactly the 'most silent failures at this
stage' the plan doc warns about."

**Gap closed (2026-12-29).** Until this date `03b` fitted the per-season mapping but `04` never applied
it, so `04b` onward was built from unmapped ERA5 GHI. Step 2b now applies it. Daytime MBE (ERA5 minus
POWER, W/m²) went from 17.27 to 0.05 (Winter), 34.14 to 0.15 (Summer), −30.03 to −0.03 (Monsoon) and
−13.22 to −0.11 (Retreat); see `data/preprocessed/ghi_quantile_mapping_report.csv`. The pipeline was
re-run from `04`: cluster membership, PCM rankings and physics-validation results did not change, while
the irradiance-based signature indices and clustering metrics did.

### Variable pairs compared

| ERA5 column | NASA POWER column |
|---|---|
| `era5_GHI` | `power_ALLSKY_SFC_SW_DWN` |
| `era5_GHI_clearsky` | `power_CLRSKY_SFC_SW_DWN` |
| `era5_T_amb` | `power_T2M` |
| `era5_RHum` | `power_RH2M` |
| `era5_W_spd` | `power_WS10M` |

Statistics are pooled over all rows — **no stratification by season, event, point or year**. There
is therefore no evidence about whether the GHI disagreement is uniform across the year or
concentrated in particular months. (Check F, the multi-year trend plot, is committed as a figure
but the statistics CSV carries no per-year breakdown.)

### Reading the other three rows

**RHum (+11.4 %, r = 0.740).** ERA5's relative humidity here is *derived* — the Magnus formula on
`t2m` and `d2m` — while POWER's `RH2M` is its own product. An 11-point offset between the two is a
plausible model-versus-model disagreement rather than a processing artefact, but it is
**unaddressed and reaches the clustering matrix**: `04b` takes `RH_mean` from the ERA5 side (there
is no `CANON_MAP` entry for it), and `RH_mean` is a `PCA_BLOCK` member and the basis of `HSI`.
`02b` computes an unused `RH_mean_true` from POWER.

**Wind (−1.14 m/s, r = 0.540).** Both products are nominally 10 m winds, so the heights match; the
disagreement reflects differing surface-roughness and orographic treatments over complex terrain,
which is exactly where 45 Himalayan-foothill points would show it. The mean disagreement is ~80 % of
the cleaned ERA5 mean of 1.43 m/s. `wind_mean` reaches the clustering matrix from the ERA5 side, and
`02b`'s `wind_mean_true` is likewise unused.

### Which side each clustering-matrix column comes from

| Signature column | Source | Affected by a measured disagreement? |
|---|---|---|
| `GHI_daily_kWh`, `kt_mean`, `kt_std`, `SAI`, `cloudy_frac`, `CCI` | NASA POWER (Tier 2) | No |
| `DTR`, `Ta_mean`, `Ta_p95`, `Ta_p05`, `HDD18`, `CDD24`, `seasonality` | NASA POWER (Tier 2) | No |
| `GHI_mean` | ERA5 noon GHI — **RESOLVED (2026-09)**, deaccumulation bug fixed | No longer, was **Yes — the −211 W/m² problem** |
| `RH_mean` | NASA POWER (Tier 2) where available, ERA5 proxy fallback | **RESOLVED (2026-09)** — see note below |
| `HSI` | ERA5 (`RH_mean_proxy` × dew-point-depression fraction) | Still ERA5-only, no Tier-2 equivalent exists for HSI itself |
| `wind_mean` | NASA POWER (Tier 2) where available, ERA5 proxy fallback | **RESOLVED (2026-09)** — see note below |
| `monsoon_index` | ERA5 precipitation ratio, permanently proxy | Unquantified (no POWER precipitation) |
| `elevation_m` | Real per-point elevation from ERA5 geopotential (was `elev_proxy` = ERA5 `P_atm`) | **RESOLVED (2026-09)** — no longer pressure-derived |

**RESOLVED (2026-09) — this table's "no override"/"add to CANON_MAP" note was based on an
outdated read of the code.** `04b`'s `CANON_MAP` already had `"RH_mean": "RH_mean_true"` and
`"wind_mean": "wind_mean_true"` entries — the actual bug was that the Tier-1 fallback columns were
stored as plain `RH_mean`/`wind_mean` instead of the `_proxy`-suffixed names every other index uses,
so the fallback logic looked for `RH_mean_proxy` (which didn't exist) and silently produced NaN
instead of falling back to the real Tier-1 value whenever Tier-2 coverage was missing. Fixed by
renaming the Tier-1 columns. Currently latent (zero measurable impact) since this dataset has 100%
Tier-2 coverage for both variables across all 45 points.

## A.9 Mathematical operations

Magnus RH · vector wind magnitude/direction · first-difference de-accumulation with 12-hourly reset
handling · pvlib SPA solar position · Ineichen clear-sky · clearness-index ratio with a low-light
floor · beam/diffuse closure · nearest-neighbour 1-D `argmin` snapping · nearest-in-time index
lookup with a tolerance · daily summation and min/max/mean aggregation · degree-day accumulation ·
run-length encoding for consecutive cloudy days · coefficient of variation for seasonality.

## A.10 Literature support

**None present in the source files for Phase 2.** `02_combine_uttarakhand.py` names `pvlib` and the
string `"ineichen"` but cites no paper; there is no ERA5 product citation, no NASA POWER citation,
no SPA citation, no clear-sky-model citation, and no decomposition-model reference anywhere in
`era5-uttarakhand/`. See `13_LITERATURE_MAPPING.md`.

## A.11 Validation

| Check | Result |
|---|---|
| Noon peaks GHI and T_amb (timezone) | **PASS** — post-fix noon GHI ≈683 W/m² still clearly the daily peak (was 61 vs 1 vs 19 W/m², same peak-shape conclusion); 22.8 vs 15.3 vs 21.7 °C |
| Full point/day/event coverage | **PASS** — 493,155 = 45 × 3,653 × 3 exactly |
| Clear-sky cross-source agreement | **PASS** — MBE +5.3 W/m², r = 0.9923 |
| Temperature cross-source agreement | **PASS** — MBE −0.089 °C, r = 0.902 |
| All-sky GHI cross-source agreement | **RESOLVED (2026-09), now PASS** — was **FAIL** (MBE −211.4/−602 W/m² across two pre-fix runs, r = 0.432/-0.03, branch MANUAL_REVIEW); now MBE +19.6 W/m², r = 0.759, branch QUANTILE_MAP |
| Humidity cross-source agreement | **MARGINAL** — MBE +11.4 %, r = 0.740, unaddressed (not touched by the deaccumulation fix — `t2m`/`d2m` are instantaneous fields, never passed through `deaccumulate()`) |
| Wind cross-source agreement | **MARGINAL** — MBE −1.14 m/s, r = 0.540, unaddressed (also unaffected — `u10`/`v10` are instantaneous) |
| Tier-2 daily coverage | **PASS** — 45/45 points, 0 skipped, 164,385 point-days |

## A.12 Outputs

| File | Rows | Committed? |
|---|---|---|
| `data/processed/climate_uttarakhand_points.csv` | **493,155** × 36 cols | No (git-ignored) |
| `data/processed/daily_aggregates_uttarakhand.csv` | ≤ 164,385 | No |
| `data/processed/tier2_signature_uttarakhand.csv` | ≤ 45 | No |
| `data/plots/raw/*.png` + `C_era5_vs_power_stats.csv` | 6 + 1 | **Yes** |
| `data/plots/raw_interactive/*.html` + `C_era5_vs_power_stats.csv` | 6 + 1 | **Yes** |

## A.13 Dependencies

`xarray`, `netCDF4` (and optionally `scipy`/`h5netcdf` as engine fallbacks), `pvlib`, `pandas`,
`numpy`; `matplotlib` + `seaborn` for `03`; `plotly` + `folium` + `branca` for `03b`.

---

# PART B — Phase 2: Preprocessing & Quality Control

**Script**: `04_preprocess_uttarakhand.py` (13 steps), with post-hoc QA by
`04c_postprocess_plots.py` and `04c_interactive_postprocess_qc.py`.

## B.1 Purpose and the schema note it leads with

> The old `04_preprocess_uttarakhand.py` assumed one row per `(city, hour)` — a continuous 24 h/day
> series. This dataset is one row per `(point_id, date, event)` with `event ∈ {sunrise, noon,
> sunset}` — **3 samples/day, not 24**. Every "rolling"/"lag"/"delta" concept below is therefore
> redefined over EVENT OCCURRENCES within a `(point_id, event)` group, sorted by date — e.g.
> "lag7" = the same sun-event 7 days earlier, not 7 hours earlier.

This is the single most important fact to carry into any methodology write-up about this script.

## B.2 Steps 1–3b — inspection, physical validation, outlier flagging

**Step 1 — Dataset inspection.** Shape, dtype counts, duplicate `(point_id, date, event)` count
(dropping any), and the top-15 missing-% columns. Everything is appended to `report_lines` and
written to `qc_report.txt`.

**Step 2 — Physical validation.** Out-of-range values become **`NaN`, never clipped** — the in-code
comment: "matches your 'safer than clipping' rule."

| Column | Lower | Upper | Values flagged (observed) |
|---|---|---|---|
| `era5_LW_down` | **50 W/m²** | 600 W/m² | **0** (was 363,525 / 73.7 % before the 2026-09 deaccumulation fix) |
| `era5_P_atm` | **850 hPa** | 1060 hPa | **182,899 (37.1 %)** |
| `era5_GHI`, `era5_DNI`, `era5_GHI_clearsky` | 0 | 1400 W/m² | 0 |
| `era5_DHI` | 0 | 900 W/m² | 0 |
| `era5_CSI` | 0 | 1.5 | 0 |
| `era5_T_amb` | −30 °C | 55 °C | 0 |
| `era5_T_dew` | −30 °C | 40 °C | 0 |
| `era5_RHum` | 0 % | 100 % | 0 |
| `era5_W_spd` | 0 m/s | 50 m/s | 0 |
| `era5_cloud_cover` | 0 | 1 | 0 |
| `era5_precipitation` | 0 mm | 200 mm | 0 |
| `era5_SZA` | 0° | 180° | 0 |
| `power_*` (5 columns) | see `02_DATA_SOURCES_AND_VARIABLES.md` | | 0 |

Counts are from `data/plots/post_preprocess/C_qc_flag_counts.csv`, which `04c` parses out of
`qc_report.txt`. Columns absent from that CSV had zero flags.

Then night masking: where `era5_SZA ≥ 90°`, all of `era5_GHI, era5_DNI, era5_DHI,
era5_GHI_clearsky, era5_CSI` are forced to `0.0`. Finally `era5_RHum` and `power_RH2M` are
hard-clipped to [0, 100].

**Step 3 — Hampel / MAD outlier flagging.**

```python
HAMPEL_WINDOW = 15;  HAMPEL_N_SIGMA = 3.0
HAMPEL_COLS   = era5_GHI, era5_T_amb, era5_RHum, era5_W_spd, era5_cloud_cover
threshold     = 3.0 × 1.4826 × rolling_MAD          # 31-occurrence centred window, min_periods=5
is_outlier   &= roll_mad > 1e-6                     # skip flat/constant stretches
```

Per `(point_id, event)` series sorted by date — the window is ±15 occurrences of the *same sun
event*, roughly ±15 days. **Policy: flag → `NaN`, never delete.**

| Column | Flagged | % of 493,155 |
|---|---|---|
| `era5_cloud_cover` | **49,519** | 10.04 % |
| `era5_GHI` | **32,368** | 6.56 % |
| `era5_W_spd` | 11,350 | 2.30 % |
| `era5_T_amb` | 9,762 | 1.98 % |
| `era5_RHum` | 8,814 | 1.79 % |
| **Total** | **111,813** | |

**Both high rates have the same cause: univariate MAD filtering misapplied to variables whose
variance is the signal.** `era5_cloud_cover` is a bounded [0, 1] strongly bimodal variable (clear or
overcast), so a rolling median sits near an extreme, the MAD is small, the 3σ threshold is tight,
and genuine clear↔overcast transitions get flagged. `era5_GHI`'s day-to-day variability at a fixed
sun event is genuinely large in the monsoon, so real cloud-driven variation is winsorised as
outliers. Excluding those two columns from `HAMPEL_COLS`, or widening `HAMPEL_N_SIGMA` for them,
is the targeted fix — clouds are weather, not errors.

**Step 3b — Yeo-Johnson skew diagnostic**, report-only, on `era5_GHI, era5_W_spd,
era5_precipitation, era5_cloud_cover, era5_T_amb`. Writes `yeo_johnson_skew.csv`. **No column is
transformed.** Values for this run are **not available in the source files**.

## B.3 Step 4 — Hierarchical imputation

Four tiers, in order, over every column in `IMPUTE_COLS` (all numerics except `lat, lon,
population, weight, grid_lat, grid_lon, month, DOY, year, season_code`):

| Tier | Method | Scope |
|---|---|---|
| (a) | `interpolate(method="linear", limit=3, limit_area="inside")` | within each `(point_id, event)` series |
| (b) | `ffill(limit=3).bfill(limit=3)` | same |
| (c) | point median → `impute_zone` median → global median | progressively coarser |
| (d) | MICE (`IterativeImputer`, `max_iter=10`, `random_state=42`, `sample_posterior=False`) | fit on a ≤ 300,000-row sample |

**The `impute_zone` grouping** is a throwaway `KMeans(n_clusters=min(8, 45), random_state=42,
n_init=10)` on `lat`/`lon` only. The script is emphatic: "this is **NOT** the Phase 4 climate
clustering, just named `impute_zone` to avoid confusion with it." With 45 points and 8 zones, each
averages 5–6 points; `README_PREPROCESSING.md` warns this "will produce noticeably coarser zones
with 45 points to group."

**Tier counts (from the local, git-ignored `qc_report.txt`):** 294,931 cells were imputed in total
(2.848 % of the imputable matrix); 175,093 were still missing after tiers (a)+(b), 0 after the
median tier (c), so **MICE (d) was not needed in the current run**. `04c`'s parser extracts only the
`physical_bounds` and `hampel_MAD` categories into the committed CSV.

## B.4 Steps 5–9c — validation, feature engineering, occurrence-based features

**Step 5 — Temporal validation.** Warns for any `(point_id, event)` series with fewer than
`0.99 × expected_days` rows, and re-checks for duplicate keys. Per-series warnings for this run are
**not available in the source files**.

**Step 6 — Feature engineering** (7 features):

| Feature | Definition |
|---|---|
| `era5_W_dir_sin` / `era5_W_dir_cos` | `sin/cos(radians(W_dir)) × W_spd` |
| `era5_cloud_opacity` | `1 − CSI.clip(0,1)` |
| `era5_T_depression` | `T_amb − T_dew` |
| `is_daytime` | `(SZA < 90).astype(int)` |
| `ist_hour_decimal` | `time_utc + 5 h 30 m` as a decimal hour |
| `solar_hour_angle` | `(ist_hour_decimal − 12) × 15` degrees |

Computed per row "since there's no fixed 'hour' column in this schema — each sun-event happens at a
different UTC hour depending on point and date."

**Step 7 — Lag features.** `LAG_COLS` = `era5_GHI, era5_T_amb, era5_RHum, era5_W_spd,
era5_cloud_cover, era5_CSI`; `LAG_OCCURRENCES = [1, 7, 30]`, shifted within `(point_id, event)`
groups → **18 features**.

**Step 8 — Rolling stats.** `ROLL_OCCURRENCES = [7, 30]`, trailing mean + std (`min_periods=3`, std
`fillna(0)`) → **24 features**.

**Step 9 — Delta features.** 1-occurrence `diff()` (`fillna(0)`) for `era5_T_amb`, `era5_GHI`,
`era5_cloud_cover` → **3 features**.

18 + 24 + 3 = 45, matching the "Engineered features: 45" figure in
`data/plots/verify_preprocessing/07_preprocessing_summary.png` exactly.

**Step 9c — Lag-warm-up row drop.** Rows where `era5_GHI_lag30d` is `NaN` are dropped, "before
imputation/scaling see them, rather than let step 4's imputation quietly paper over what is
actually 'this occurrence is too early in this point's series to have a 30-days-prior lag'."

**Observed: 493,155 → 489,105 rows, i.e. exactly 4,050 dropped = 45 points × 3 events × 30
occurrences.** Every group lost precisely its 30-row warm-up, with none lost anywhere else.
Retention **99.2 %**.

**Step 9b — Savitzky-Golay diagnostic.** One sample point, `event == "noon"`, the median year; raw
vs `savgol_filter(polyorder=3)` with a window of up to 31. Visual QA only — the dataframe is
untouched. Not committed.

## B.5 Steps 10–11 — correlation and VIF

Pearson + Spearman on a ≤ 50,000-row sample of daytime rows over 15 columns, and
`variance_inflation_factor` on the same sample after dropping constant columns. **Nothing is
dropped on the basis of VIF** — it is reported only. Outputs `correlation_pearson.csv`,
`correlation_spearman.csv`, `correlation_heatmaps.png`, `vif_report.csv`, none committed, so the
actual values for this run are **not available in the source files**.

Both `README_PREPROCESSING.md` and `PREPROCESSING_STEPS.md` pre-empt the VIF result: near-infinite
VIF among `GHI/DNI/DHI/CSI` is expected and **structural**, because DNI and DHI are algebraically
derived from GHI. `README_PREPROCESSING.md` adds a small-N caveat: "step 11's VIF report is
computed over fewer independent spatial samples."

## B.6 Steps 12–13 — scaling and the hard gate

**Step 12 — leakage-safe MinMax scaling.** A separate `MinMaxScaler` **per column**, fitted on the
first `TRAIN_FRAC = 0.70` of the globally date-sorted rows, applied to the whole file. Scalers
pickled to `scalers.pkl`; output to `uttarakhand_cleaned_scaled.csv`. `SKIP_SCALE` excludes
identifiers, coordinates, calendar columns, `impute_zone` and `is_daytime`.

Because the sort is date-primary and the panel is balanced, this is a true chronological cut —
training is roughly 2016-02 to 2023-01.

The physical/scaled separation is enforced by design and `04b` reads only the physical file.
`PREPROCESSING_STEPS.md` gives the reason: "the signature indices (kWh/day, HDD18, etc.) are
non-linear functions of physical values and would be silently corrupted by pre-scaling."

**Step 13 — the hard gate.**

| Check | Criterion | Verifiable from committed artefacts? |
|---|---|---|
| Physical file: zero NaN in `IMPUTE_COLS` | `== 0` | **Yes — PASS** |
| Physical file: zero Inf | `== 0` | No |
| Scaled file: **train portion** within [0, 1] | `min ≥ −1e−6`, `max ≤ 1+1e−6` | No |
| Zero duplicate `(point_id, date, event)` | `== 0` | Indirect — the exact 489,105 = 493,155 − 4,050 arithmetic is only consistent with zero duplicates |
| All 8 required columns present | present | **Yes** — all 8 appear downstream |

The gate deliberately checks only the *training* portion of the scaled file, reporting the full-file
out-of-range fraction as **informational**: val/test rows may legitimately exceed [0, 1] "if the
val/test period contains a value more extreme than anything seen in training (e.g. a record hot day
in 2024 that wasn't in the 2016-2022 training window) — that's expected, not a bug."

**The final `RESULT: n/5 checks passed` line and `qc_report.txt` itself are not committed**, so the
gate's own verdict cannot be read directly. The two checks that *can* be corroborated both pass.

## B.7 Verified Phase 2 outcome

From `data/plots/verify_preprocessing/07_preprocessing_summary.png`:

| Metric | Value |
|---|---|
| Input records | 493,155 |
| Output records | **489,105** |
| Data retention | **99.2 %** |
| Input dimensions | 37 (includes `elevation_m`, added 2026-09) |
| Output dimensions | **90** |
| Core climate variables | 6 |
| Engineered features | 45 |
| Completeness of all 6 core variables | **100.0 % each** |
| Rows with no missing data | **489,105 (100.0 %)** |

**Zero residual missing data** — this independently confirms step 13's first gate condition passed,
and satisfies `04c`'s check A ("should be essentially all-zero; if not, step 4's imputation didn't
cover something and step 13's hard gate should already have failed").

## B.8 Cleaned-file distributions (observed)

From `data/plots/verify_preprocessing/01_climate_distributions.png` (regenerated 2026-11, post-fix), over all 489,105 rows:

| Column | Mean | Std | Min | Max |
|---|---|---|---|---|
| `era5_T_amb` (°C) | 20.07 | 7.69 | **−5.00** | 42.22 |
| `era5_RHum` (%) | 68.99 | 19.00 | 8.96 | 100.00 |
| `era5_W_spd` (m/s) | 1.43 | 0.75 | 0.00 | 9.08 |
| `era5_P_atm` (hPa) | 901.90 | 47.66 | **850.00** | 1001.65 |
| `era5_GHI` (W/m²) | **240.47** | 330.36 | 0.00 | **1101.00** |
| `era5_precipitation` (mm) | 0.19 | 0.80 | 0.00 | 63.91 |

Three observations for a write-up:

1. **`era5_T_amb` minimum is exactly −5.00 °C** — precisely the `02_combine` cut boundary, not a
   climatological floor. Sub-−5 °C high-altitude winter sunrise values were removed at the merge
   step and then imputed.
2. **`era5_P_atm` minimum is exactly 850.00 hPa** — precisely the `BOUNDS` lower limit. 850 hPa is
   ≈ 1,450 m in a standard atmosphere, so **37.1 % of readings from the pipeline's
   higher-elevation points were destroyed and replaced by imputed values pulled toward
   lower-elevation medians.** Only *low* values were removed, so the imputation is directionally
   biased upward. The histogram is visibly multi-modal (peaks near 850–860, ~895, ~910 and
   ~965–980 hPa) — that is the real elevation stratification of the 45 points, truncated at its low
   end with a large spike on the boundary. **This 850 hPa bound issue is still open** — it was not
   touched by the 2026-09 fixes. What HAS changed: this column is no longer the pipeline's
   elevation signal. `elev_proxy = mean(era5_P_atm)/1013.25` **used to be** a `PCA_BLOCK` member
   (the one signature index encoding elevation, computed from exactly the column this bound
   compresses); `00c_attach_elevation.py` now supplies real per-point `elevation_m` from ERA5
   geopotential instead, so `PCA_BLOCK` no longer touches `era5_P_atm` at all. The 850 hPa
   truncation is therefore a real, still-unfixed data-quality issue for `era5_P_atm` itself (and
   anything still reading that column directly), but it no longer contaminates elevation/clustering.
3. **`era5_GHI` was anomalously low before the 2026-09 deaccumulation fix** (mean 21.03, max 702.74 W/m²) — see Part A.3. Post-fix, with the quantile mapping of step 2b, the mean is 240.47 W/m² and the maximum 1,101.00 W/m².

## B.9 Post-cleaning QA (`04c_postprocess_plots.py`)

Six checks, run **after** `04` on `uttarakhand_cleaned_physical.csv`. All six outputs are committed
to `data/plots/post_preprocess/`, five with interactive twins.

| Check | Purpose (from the docstring) | Output |
|---|---|---|
| A | Missing-data heatmap post-clean — "should be essentially all-zero" | `A_missing_post.png` / `.html` |
| B | Distribution sanity — "watch for imputation spikes (a suspicious mode exactly at the point/zone/global median)" | `B_distributions_post.png` / `.html` (43 MB) |
| C | Physical-bounds vs Hampel flag counts, parsed from `qc_report.txt` | `C_qc_flag_counts.png` **+ `C_qc_flag_counts.csv`** |
| D | Lag-feature sanity — GHI vs GHI-7-days-prior, "should be positive and clearly structured … not noise" | `D_lag_sanity.png` / `.html` |
| E | One point's cleaned noon-GHI series for one year with 7 d/30 d rolling means — "seasonal shape should look smooth, not flattened" | `E_point_timeseries.png` / `.html` |
| F | Post-clean correlation heatmap including the step-6 engineered features | `F_correlation_post.png` / `.html` |

`C_qc_flag_counts.csv` is the **only committed artefact anywhere in the repository that carries QC
counts**, and it carries the evidentiary weight of this entire Part B.
`04c_interactive_postprocess_qc.py` implements A, B, D, E, F only — "the qc_report.txt bar chart C
is trivial enough to leave as-is in the PNG script."

## B.10 Inputs, outputs, dependencies

**Inputs**: `data/processed/climate_uttarakhand_points.csv`.

**Outputs** (all under the git-ignored `data/preprocessed/`, none committed):
`uttarakhand_cleaned_physical.csv` (→ Phase 3), `uttarakhand_cleaned_scaled.csv`, `scalers.pkl`,
`qc_report.txt`, `correlation_pearson.csv`, `correlation_spearman.csv`, `correlation_heatmaps.png`,
`vif_report.csv`, `yeo_johnson_skew.csv`, `savitzky_golay_diagnostic.png`.

**Dependencies**: `pandas`, `numpy`, `scipy` (`stats`, `signal.savgol_filter`), `scikit-learn`
(`MinMaxScaler`, `KMeans`, `IterativeImputer`), `statsmodels` (VIF), `matplotlib`, `seaborn`;
`plotly` for `04c_interactive`.

---

# PART C — Combined Problems / Risks

Ranked by severity.

1. **~~`deaccumulate()`'s assumption is unverified~~ — RESOLVED (2026-09).** Was the
   highest-severity open item in the pipeline. Confirmed by opening the raw `*_accum.nc` files
   (2016/2020/2025): the CDS/cfgrib pipeline delivers `ssrd`/`strd`/`tp` already as per-step values,
   not cumulative-since-reset, so `diff()` was computing a "delta of hourly totals." Fixed to return
   the raw per-step value directly. `era5_GHI` feeds `era5_CSI`, `era5_DHI`, `era5_cloud_opacity`,
   every Tier-1 solar index, and `GHI_mean` (in the clustering matrix) — all now correct.
2. **~~The cross-source disagreement was measured and never acted upon.~~ RESOLVED.**
   `03b_agreement_analysis.py`'s decision branch is now `QUANTILE_MAP` (was `MANUAL_REVIEW`),
   reflecting the GHI fix above (MBE +19.6 W/m², r = 0.759, was MBE −211.4/−602 W/m², r = 0.432/-0.03).
3. **`era5_P_atm`'s 850 hPa lower bound is mis-specified for Uttarakhand** and still destroys
   37.1% of the column one-sidedly — **still open**, not touched by the 2026-09 fixes. It no longer
   contaminates the elevation signal specifically, since `elev_proxy` (pressure-derived) has been
   replaced by real `elevation_m` (from ERA5 geopotential) in the clustering matrix — but the
   `era5_P_atm` column itself is still one-sidedly truncated for anything else that reads it.
4. **~~`era5_LW_down`'s 50 W/m² bound destroyed 73.7%~~ RESOLVED.** Was a second independent
   fingerprint of the deaccumulation bug (item 1) — no longer appears in `C_qc_flag_counts.csv` at
   all post-fix.
5. **The Hampel filter flagged 10.0 % of `era5_cloud_cover` and 6.6 % of `era5_GHI`** — a known
   weakness of univariate MAD filtering on bounded bimodal and high-variance-by-nature variables.
   111,813 values across five columns were replaced by imputation.
6. **Imputed and flagged cells are unmarked in the output.** With 111,813 Hampel-NaN'd values plus
   182,899 bounds-NaN'd values (`era5_P_atm` only, post-fix) all imputed and unlabelled, a consumer of
   `uttarakhand_cleaned_physical.csv` cannot distinguish measured from reconstructed values. Adding
   `{col}_imputed` booleans would cost little and would let `09`'s caveat text be specific. (The
   *PCM* database does carry `*_imputed` flags; the climate data does not.)
7. **~~RHum's +11.4% and wind's −1.14 m/s offsets reach the clustering matrix while `02b`'s
   already-computed `RH_mean_true`/`wind_mean_true` sit unused~~ RESOLVED, but not the way this item
   originally framed it.** `CANON_MAP` already had the entries (`"RH_mean": "RH_mean_true"`,
   `"wind_mean": "wind_mean_true"`) — the real bug was a naming mismatch (Tier-1 columns lacked the
   `_proxy` suffix the fallback logic expected), not missing entries. Fixed by renaming the Tier-1
   columns. Currently latent (100% Tier-2 coverage means this was never actually corrupting current
   results) but fixed for robustness.
8. **`avg_sdirswrf`'s three-name matcher applies one unit convention to three fields** — a latent
   3600× hazard, low-probability given what `01` requests, but unverified.
9. **`get_solarposition()`'s method is not pinned** in `compute_solar()` while it *is* pinned in
   `00b`. One-line reproducibility fix.
10. **Bounds applied in `02` are narrower than those in `04` and are counted nowhere** — the
    `T_amb < −5 °C` cut in particular is state-inappropriate.
11. **`CSI = 0` is three-way ambiguous** (true darkness / clear-sky floor / night mask).
12. **DHI is a closure residual with no independent basis** and should not be presented as a
    modelled diffuse quantity.
13. **Matched timestamps are not persisted**, so per-row temporal match quality is unauditable.
14. **Cross-source statistics are pooled, not stratified** by season, event, point or year.
15. **`ETR` is computed and discarded.**
16. **None of the QC report artefacts are committed** — `qc_report.txt`, `vif_report.csv`,
    `yeo_johnson_skew.csv`, the correlation CSVs and `pca_loadings.csv` are all git-ignored, so the
    step-13 verdict and every diagnostic table are uncheckable from this repository.
    `C_qc_flag_counts.csv` is the sole exception.

---

# PART D — Combined Status

**Phase 2 is COMPLETE and its structural results are strong.**

What went right, and is worth reporting positively:

- **Full coverage with zero loss at the merge**: 493,155 rows = 45 × 3,653 × 3 exactly. No
  `(point, date, event)` failed the 3-hour match on either source.
- **The timezone/sun-event design works**: check B confirms noon peaks both GHI and T_amb.
- **Clear-sky modelling is independently corroborated** at r = 0.9923 / MBE +5.3 W/m² against NASA
  POWER, validating coordinates, timing, grid snapping and the altitude assumption's effect on the
  Ineichen model in one number.
- **The Tier-2 repair delivered**: 45/45 points, 0 skipped, 164,385 point-days, and it insulated
  the clustering matrix's entire temperature and solar block from the ERA5 GHI problem.
- **Cleaning is surgical**: 99.2 % retention, with the only losses being exactly the 4,050-row
  structural lag warm-up, and zero residual missing values afterwards.

What used to be not right, now resolved (2026-09):

- **~~The all-sky ERA5 GHI is roughly an order of magnitude low~~ — fixed.** `deaccumulate()`
  returns the raw per-step value directly now; verified against raw NetCDF and against NASA POWER
  cross-source agreement (r = 0.759, was 0.432).

What remains genuinely open:

- **The 850 hPa pressure bound still compresses `era5_P_atm`** for high-elevation points — this no
  longer affects the clustering matrix (which now uses real `elevation_m`, not a pressure-derived
  proxy), but the column itself is still one-sidedly truncated for any other use.

The GHI fix strengthens the Phase 3–6 chain further (the two-tier design had already insulated the
canonical solar indices from it); the P_atm bound should still be stated plainly wherever
`era5_P_atm` itself is reported.


---

# Source File 5: 05_PHASE_3_AUDIT.md
Source: `docs/uttarakhand/05_PHASE_3_AUDIT.md`

# 05 — Phase 3 Audit: Climate Signature Construction

**Scripts**: `04b_climate_signature.py`, `04d_signature_interactive.py`

**Status**: **RUN.** Confirmed indirectly — every Phase 4–6 artefact consumes its output, and the
per-point signature values are visible in `data/plots/verify_clustering/05_cluster_profiles.png`.
The output CSV itself is under the git-ignored `data/processed/` tree and is **not present in this
repository**.

---

## Purpose

Collapse each point's entire 10-year, 3×-daily record into **one row per `point_id`**. That row is
the object Phase 4 actually clusters — not the raw data.

The v3.0 change this script implements is stated in its own docstring:

> The earlier version only used the 3-events/day merged CSV and approximated `GHI_daily_kWh` with a
> half-sine formula, and `DTR` as (noon − sunrise). Those are proxies, not measurements, and the
> plan doc (v3.0 Section 4.3, "Repair 1") is explicit that this is the single highest-value
> remaining data task.

## Hard gate

```python
if not TIER2_FILE.exists():
    raise FileNotFoundError(
        f"{TIER2_FILE} not found. Run 02b_build_daily_aggregates.py first …
         This script cannot proceed without it (plan v3.0 Repair 1).")
```

`04b` will **not** run on Tier-1 proxies alone. This is a real, enforced dependency, not a comment.

## Inputs

- `data/preprocessed/uttarakhand_cleaned_physical.csv` — the **physical-units** file only. `04b`
  never reads the scaled file, because the signature indices (kWh/day, HDD18, CDD24, …) are
  non-linear functions of physical values and would be silently corrupted by pre-scaling.
- `data/processed/tier2_signature_uttarakhand.csv` — `02b`'s output.

## Processing — the six numbered stages

| Stage | What it does |
|---|---|
| [1/6] | Build Tier-1 sun-event signature vectors, one row per `point_id` |
| [2/6] | Left-join Tier-2, report `Points with Tier-2 coverage: n/45`, set canonical columns |
| [3/6] | Derive `Tm_target_C`, `T_mains_est_C`, `L_required_kJ_per_kg` |
| [4/6] | Add 5 interaction terms |
| [5/6] | PCA on the correlated temperature/pressure block; build the clustering column list |
| [6/6] | z-standardise the clustering matrix, join it back, write the output |

### Stage 1 — Tier-1 construction

`daily_frame()` pivots each point's records to one row per date with columns
`{era5_T_amb, era5_GHI, era5_CSI, era5_RHum, era5_precipitation, era5_T_dew} × {sunrise, noon,
sunset}`. The Tier-1 indices are computed from that pivot plus the long-form frame.

The `GHI_daily_kWh_proxy` half-sine formula, which is the one worth recording explicitly:

```python
daylen_hours = (sunset_time_utc − sunrise_time_utc).total_seconds() / 3600
ghi_kw       = noon_GHI / 1000
daily_kwh    = (2.0 / π) · ghi_kw · daylen_hours
```

It uses the **actual** `sunset − sunrise` interval from `suntimes.csv`, not a nominal 12 h, which is
the right choice for a latitude band whose day length swings ~4 h across the year.

Two indices are **explicitly flagged as proxies** in the docstring:

- `DTR_proxy = noon T − sunrise T` — a lower bound on the true diurnal range, because true `Tmax`
  typically lags solar noon by 1–3 h.
- `monsoon_index` — "a JJAS *fraction*, not an absolute rainfall total, since precipitation is only
  sampled 3x/day."

### Stage 2 — the canonical merge

`CANON_MAP` has 13 entries. For each, the canonical column takes the **true Tier-2 value where
present** and falls back to the Tier-1 proxy otherwise:

```python
sig[canon] = sig[true_col].where(sig[true_col].notna(), sig.get(f"{canon}_proxy", np.nan))
```

| Canonical column | Tier-2 source | Tier-1 fallback |
|---|---|---|
| `GHI_daily_kWh` | `GHI_daily_kWh_mean` | `GHI_daily_kWh_proxy` |
| `DTR` | `DTR_true_mean` | `DTR_proxy` |
| `kt_mean`, `kt_std` | `kt_daily_mean`, `kt_daily_std` | `kt_mean_proxy`, `kt_std_proxy` |
| `SAI` | `SAI_true` | `SAI_proxy` |
| `cloudy_frac` | `cloudy_frac_true` | `cloudy_frac_proxy` |
| `CCI` | `CCI_true` | `CCI_proxy` |
| `HDD18`, `CDD24` | `HDD18_true`, `CDD24_true` | `HDD18_proxy`, `CDD24_proxy` |
| `Ta_mean`, `Ta_p95`, `Ta_p05` | `Ta_mean_true`, `Ta_p95_true`, `Ta_p05_true` | `Ta_*_proxy` |
| `seasonality` | `seasonality_true` | `seasonality_proxy` |

Both versions are kept side by side "purely so you can report 'proxy vs. true agreement' in your
methodology," and **both are excluded from the clustering matrix** so only the canonical version
clusters.

**Three signature columns have no Tier-2 counterpart** and remain sun-event/ERA5-derived: `HSI`,
`monsoon_index`, `elevation_m` (real per-point elevation, static per point — see the elevation note
below) — plus `GHI_mean` (mean noon `era5_GHI`), which carries no `_proxy` suffix at all and
therefore enters the clustering matrix directly. **RESOLVED (2026-09):** this used to also list
`RH_mean`/`wind_mean` here, on the claim that `02b`'s `RH_mean_true`/`wind_mean_true` had no
`CANON_MAP` entry. That was inaccurate — `CANON_MAP` already had both entries; the actual bug was
that the Tier-1 fallback columns were named `RH_mean`/`wind_mean` instead of the `_proxy`-suffixed
names the fallback logic expected, so the Tier-2 override silently resolved to NaN instead of the
Tier-1 value whenever Tier-2 coverage was missing. Fixed by renaming the Tier-1 columns. Currently
latent (100% Tier-2 coverage in this dataset) but fixed for robustness. See `04_PHASE_2_AUDIT.md`
Part A.8.

The script prints `Points with Tier-2 coverage: n/45` and warns for any point that fell back to a
proxy. **The actual coverage number is not available in the source files**, but `02b`'s confirmed
45/45-point, 164,385-point-day run implies full Tier-2 coverage.

### Stage 3 — derived PCM targets

**RESOLVED — this block described a formula version predating the 2026-09 fixes** (the code's own
comments record: "Previous code: DRAW_RATE_KG_PER_S = 60.0/1000/60 -> 0.001 kg/s (WRONG)" — that
rate/volume formula was missing water's density factor, making `L_required` ~1000x too small). The
CURRENT formula, verified against `04b_climate_signature.py` lines 63-93 and 262-276:

```python
T_DELIVERY_C  = 50.0
DT_APPROACH_C =  7.0
TM_TARGET_C   = 57.0                                  # constant baseline for every point, by design
                                                       # (regime-capped for some clusters by
                                                       # 07b_charging_feasibility.py — see
                                                       # 07_PHASE_5_AUDIT.md)

DRAW_VOLUME_L       = 300.0                           # litres/day (domestic household)
DRAW_MASS_KG        = DRAW_VOLUME_L * 1.0             # kg (water density ~1 kg/L)
CP_WATER            = 4.186                           # kJ/(kg*K)
ASSUMED_PCM_MASS_KG = 150.0                           # raised from 50kg after the draw-sizing fix;
                                                       # SHARE_PCM=0.5 imported from config.py

sig["T_mains_est_C"]        = sig["Ta_mean"] - 2.0
q_total_kJ                  = DRAW_MASS_KG * CP_WATER * (T_DELIVERY_C - sig["T_mains_est_C"])
sig["L_required_kJ_per_kg"] = (q_total_kJ * SHARE_PCM) / ASSUMED_PCM_MASS_KG
```

`PREPROCESSING_STEPS.md` explains the sign convention:

> the corrected v2.0 rule: `Tm_target = T_delivery + delta_T_approach` (PCM sits *above* delivery
> temperature so heat flows PCM→water during discharge; the earlier subtract-based rule had the
> sign backwards). Comes out to a constant 57 C here (50 + 7, indirect-system assumption) — held
> constant across all points **by design, not tuned per cluster** (though regime-capped downward
> for Clusters 2/3 in the K = 4 run — see `07_PHASE_5_AUDIT.md`).

`04b`'s current run prints an `L_required` range of **approximately 113-190 kJ/kg** across the 45
points. The minimum latent heat in the whole 55-row PCM database is 128 kJ/kg, so the 0.7x floor
(~79-133 kJ/kg) is largely non-binding — which `08_mcdm_ranking.py`'s own diagnostic text confirms
independently: "every candidate's latent heat comfortably clearing L_required in every cluster."

One thing still worth noting for a write-up:

- **The `− 2.0` K mains-temperature offset is still unsourced in-code.** No citation appears
  anywhere in `era5-uttarakhand/`, and it drives `L_required` directly — a stated assumption, not a
  bug.
- **There IS now a `SHARE_PCM` fractional-contribution factor (0.5, from `config.py`)** — the
  earlier claim that no such factor existed described the pre-fix formula. The PCM now supplies
  ~50% of overnight delivery, with tank sensible heat covering the rest.

### Stage 4 — 4 interaction terms (RESOLVED — a 5th was removed for exactly the reason described below)

| Term | Definition |
|---|---|
| `int_GHI_x_ktstd` | `GHI_daily_kWh × kt_std` |
| `int_DTR_x_cloudyfrac` | `DTR × cloudy_frac` |
| `int_RH_x_TaMinusTm` | `RH_mean × (Ta_mean − Tm_target_C)` |
| `int_CCI_x_1minusSAI` | `CCI × (1 − SAI)` |

A fifth term, `int_wind_x_TaMinusTsoil = wind_mean × (Ta_mean − Tsoil_proxy_C)` with
`Tsoil_proxy_C = Ta_mean − 3.0`, used to exist here — this section originally flagged that it
reduces algebraically to `3.0 × wind_mean` (a rescaled copy of `wind_mean`, not an independent
interaction) and, since `wind_mean` is also in the matrix, effectively double-weighted wind. **This
has since been fixed** (the code's own comment confirms: "REMOVED: int_wind_x_TaMinusTsoil" — only
`Tsoil_proxy_C` itself was dropped from the clustering matrix before, not this whole term). The
script now prints "Added 4 interaction terms (int_wind_x_TaMinusTsoil removed — see comment)."

### Stage 5 — PCA and clustering-matrix construction

```python
PCA_BLOCK = ["Ta_mean", "Ta_p95", "Ta_p05", "HDD18", "CDD24", "RH_mean", "elevation_m"]  # was elev_proxy
StandardScaler → PCA(n_components=0.95, random_state=42)      # retain 95% variance
loadings → pca_loadings.csv
```

The current run retains **2 components** (PC1 explains 90.7% of variance, PC2 6.8%). Loadings on
PC1: `Ta_mean`(-0.394), `Ta_p95`(-0.395), `Ta_p05`(-0.385), `HDD18`(0.360), `CDD24`(-0.358),
`RH_mean`(0.378), `elevation_m`(0.373) — a balanced contribution, not the outsized -0.33/0.59 the
old `elev_proxy` carried.

Columns removed from the clustering matrix (`DROP_FROM_CLUSTERING`):

- every `PCA_BLOCK` member (now represented by `PC1…PCn`)
- `lat`, `lon` — "never cluster on geography — plan v3.0 Section 6.2"; `05` re-prints this at run
  time
- `population`, `T_mains_est_C`, `Tsoil_proxy_C`
- every column ending `_proxy`
- every column ending `_true` or `_true_mean`

Everything else is z-standardised with `StandardScaler` and appended with a `_z` suffix. The
resulting `_z` set comprises: the non-PCA canonical indices (`GHI_mean`, `kt_mean`, `kt_std`,
`SAI`, `CCI`, `cloudy_frac`, `DTR`, `GHI_daily_kWh`, `seasonality`, `HSI`, `wind_mean`,
`monsoon_index`), `Tm_target_C`, `L_required_kJ_per_kg`, the 4 interaction terms, and `PC1…PCn`.

> **`Tm_target_C` is constant (57.0) across all 45 points**, so its z-score is a zero-variance
> column. It contributes nothing to the clustering but is not excluded.

## Climate Signature Feature-to-PCM-Property Mapping

The design principle the two-tier signature is built on is that every index must earn its place by
constraining a PCM property. The Uttarakhand implementation's mapping:

### Tier 1 — sun-event statistics

| Feature | Physical mechanism | PCM property it constrains |
|---|---|---|
| `GHI_mean` | Mean solar irradiance at the charging instant | Charging-rate feasibility; upper bound on achievable `Tm` |
| `RH_mean` | Annual mean relative humidity → condensation risk at the PCM container | Corrosion-resistance requirement; encapsulation choice |
| `HSI` | `RH_mean × fraction(T_amb − T_dew < 3 K)` — combined humidity + near-saturation signal | The corrosion-veto trigger — **implemented in `07` (2026-09)**, comparing each cluster's HSI against the 75th percentile across all clusters. **Still triggers nothing in this run** — all 55 database candidates are organic, so the veto has no inorganic candidate to reject yet, not because the logic is missing. |
| `wind_mean` | Mean wind speed → convective loss from collector and tank | Tank/collector loss coefficient; indirectly the required storage margin |
| `monsoon_index` | JJAS share of annual precipitation → seasonal charging gap | Storage sizing for the monsoon under-charging window (descriptive, not a ranking criterion) |
| `elevation_m` | Real per-point elevation (ERA5 geopotential, 196-2510m) — **was** `mean(P_atm)/1013.25`, a pressure-ratio proxy, fixed 2026-09 | Air mass into the Ineichen clear-sky model (via `02`'s per-point altitude, also fixed); PCA thermodynamic block |

### Tier 2 — true daily-integral indices

| Feature | Physical mechanism | PCM property it constrains |
|---|---|---|
| `GHI_daily_kWh` | True daily charging energy available | `L_required` sizing — the latent-heat floor |
| `kt_mean` | Annual mean clearness index → solar resource quality | Charging reliability; the `07b` regime cap uses it directly |
| `kt_std` | Day-to-day clearness variability | Charging intermittency; feeds `int_GHI_x_ktstd` |
| `SAI` | `Σ GHI / Σ GHI_clearsky` → fraction of the clear-sky resource actually delivered | Latent-heat margin requirement |
| `cloudy_frac` | Fraction of days with `kt < 0.35` | Autonomy sizing — how often the PCM must carry the load alone |
| `CCI` | Longest consecutive cloudy-day run (days) | Worst-case autonomy; the binding case for storage capacity |
| `DTR` | True `Tmax − Tmin` → daily thermal cycling magnitude | Cycling-stability requirement (`cycles ≥ 300` in Phase 5) |
| `Ta_mean` | Annual mean ambient | `T_mains_est_C` → `L_required`; PCA block |
| `Ta_p95` | Hot design percentile | Upper end of the melting window; safety at extreme heat |
| `Ta_p05` | Cold design percentile | Night-discharge environment; low-temperature cycling stress |
| `HDD18` | Heating degree-days, base 18 °C | Seasonal demand context; PCA block |
| `CDD24` | Cooling degree-days, base 24 °C | Seasonal demand context; PCA block |
| `seasonality` | `std/mean` of monthly-mean daily GHI | Seasonal resource swing → sizing for the worst month |

### Derived targets (not in the clustering matrix as discriminators)

| Quantity | Role |
|---|---|
| `Tm_target_C` = 57 °C | Drives the Phase 5 melting window `[52, 65]` °C and the Phase 6 Gaussian `f_Tm` criterion. **Constant across all points**, so it discriminates nothing. |
| `L_required_kJ_per_kg` | Drives the Phase 5 latent-heat floor `L ≥ 0.7 × L_required`. Varies with `Ta_mean` but lands well below every candidate's latent heat, so it also discriminates nothing. |

### Why the two-tier design is necessary

Neither tier alone is sufficient, and the Uttarakhand run demonstrates exactly why:

- **Tier 1 alone underestimates.** `DTR_proxy = noon − sunrise` is a lower bound on the true
  diurnal range. `GHI_daily_kWh_proxy` is a half-sine reconstruction from a single instantaneous
  sample. Degree-days from a 3-point daily mean are not degree-days from a true daily mean.
- **Tier 2 alone loses the charge/discharge instants.** The sun-event samples are the only place
  the pipeline observes conditions *at* the moments that matter thermally.
- **Tier 2 also rescued this run.** Because the canonical solar and temperature columns come from
  NASA POWER via `02b`, the clustering matrix's entire solar block was insulated from the ERA5 GHI
  magnitude anomaly documented in `04_PHASE_2_AUDIT.md` Part A.3. The `_proxy` variants carry the
  anomaly but are excluded by the suffix rule. **This is the single largest practical payoff of the
  Repair-1 design and should be reported as such.**

### PCA scope — and why the solar block is kept out

PCA is applied to `Ta_mean, Ta_p95, Ta_p05, HDD18, CDD24, RH_mean, elevation_m` (was `elev_proxy`) only — the mutually
correlated thermodynamic block. The solar and variability indices (`GHI_daily_kWh`, `kt_mean`,
`kt_std`, `SAI`, `CCI`, `cloudy_frac`, `DTR`, `seasonality`, `monsoon_index`, `HSI`, `wind_mean`)
are deliberately **kept out**, because they carry the discriminating signal for regime separation
and for PCM target derivation. Compressing them would reduce exactly the information the downstream
recommendation depends on.

### Indices that carry a known problem into the clustering matrix

| Index | Problem | Severity |
|---|---|---|
| `GHI_mean` | ERA5 noon GHI, no Tier-2 override — **RESOLVED (2026-09)**, the deaccumulation bug that deflated it ~10x is fixed | Was High, now resolved |
| `elevation_m` | **RESOLVED (2026-09)** — no longer built from `era5_P_atm`; now real elevation from ERA5 geopotential, unaffected by the 850 hPa bound issue | Was High for a montane state, now resolved |
| `RH_mean` | ERA5-side proxy fallback, used only when Tier-2 (`RH_mean_true`) is missing — **RESOLVED (2026-09)**, the fallback naming bug that could silently null this is fixed; currently 100% Tier-2 coverage so this row is canonical NASA POWER data, not ERA5, for every point in this run | Was Moderate, now resolved |
| `wind_mean` | **RESOLVED (2026-09)** — `CANON_MAP` maps it to `wind_mean_true`, so with 100% Tier-2 coverage it is NASA POWER data, not the ERA5 series with the −1.14 m/s MBE | Was Moderate, now resolved |
| `HSI` | Built on `RH_mean`; inherits whatever offset that column has (now canonical NASA POWER) | Low |
| `monsoon_index` | Permanently a 3×/day ERA5 precipitation *fraction*; JJAS here vs JJA in `SEASON_MAP` | Low (a ratio; descriptive only) |
| ~~`int_wind_x_TaMinusTsoil`~~ | **Removed** — it was algebraically `3.0 × wind_mean`; the signature now has 4 interaction terms | — |
| `Tm_target_C` | Zero-variance column | Cosmetic |

## `04d_signature_interactive.py` — explorer

Reads `climate_signature_uttarakhand.csv` and writes Folium/Plotly HTML to
`data/plots/signatures/interactive/`. Produces a multi-layer map with one toggleable layer per
index (`MAP_LAYERS = GHI_daily_kWh, Ta_mean, DTR, kt_mean, cloudy_frac, CCI, HDD18, CDD24, RH_mean,
HSI, monsoon_index, L_required_kJ_per_kg`), an interactive correlation heatmap, index-distribution
histograms, and a scatter matrix of the key PCM-facing indices "to eyeball the clustering structure
before `05` finds it formally."

**Its output directory is under the git-ignored `data/processed/` tree, so none of it is present in
this repository.**

## Outputs

| File | Contents | Committed? |
|---|---|---|
| `data/processed/signatures/climate_signature_uttarakhand.csv` | 45 rows: raw indices + `_z` columns | No |
| `data/processed/signatures/pca_loadings.csv` | PCA component loadings | No |
| `signature_correlation_heatmap.png` | 18-index correlation | No |
| `signature_distributions.png` | per-index histograms, with a constant-value special case | No |
| `point_signature_map.png` | lon/lat scatter coloured by `GHI_daily_kWh` and `monsoon_index` | No |
| `data/plots/signatures/interactive/*.html` | `04d` output | No |

None of Phase 3's own outputs are committed. The only surviving evidence of the signature values is
`data/plots/verify_clustering/05_cluster_profiles.png`, which plots six of them by cluster.

## Dependencies

`pandas`, `numpy`, `scikit-learn` (`PCA`, `StandardScaler`), `matplotlib`, `seaborn`;
`plotly` + `folium` + `branca` for `04d`.

## Validation

| Check | Result |
|---|---|
| Tier-2 file exists before running | **Enforced** — hard `FileNotFoundError` |
| Tier-2 coverage per point reported | Implemented; value not available in the source files |
| Reads the physical (unscaled) file only | **Confirmed** — `PHYSICAL_FILE` is the only climate input |
| lat/lon excluded from clustering | **Confirmed** — dropped in `DROP_FROM_CLUSTERING`, re-announced by `05` |
| PCA retains 95 % variance | Implemented (`n_components=0.95`); **2 components** (PC1 90.7 %, PC2 6.8 %) |
| Diagnostic plots handle degenerate columns | **Yes** — `signature_distributions.png` has an explicit constant-value branch, which is what `Tm_target_C` triggers |

## Problems / risks

1. **`Tm_target` is constant at 57 °C for every point at the Phase-3 (`04b`) signature stage** — a
   stated design decision. This section used to say this was "the direct cause of the identical
   survivor sets and identical #1 PCM in Phases 5 and 6" — **RESOLVED (2026-09): that was actually a
   downstream bug**, not an inevitable consequence of a constant Phase-3 `Tm_target`.
   `07b_charging_feasibility.py`'s regime-dependent Tm cap (applied per-cluster, after clustering)
   was supposed to differentiate `Tm_target` per cluster but had a normalization bug that made it a
   no-op; fixed, and Clusters 2/3 (K = 4 run) now get a genuinely lower `Tm_target` (56.51C/55.16C). See
   `07_PHASE_5_AUDIT.md`.
2. **`T_mains_est_C = Ta_mean − 2.0` is unsourced in-code** and drives `L_required` directly. Still
   an open, stated-but-uncited assumption, not a bug.
3. **~~`L_required` has no `SHARE_PCM` fractional-contribution factor~~ RESOLVED** — this described
   the pre-fix formula. The current formula imports `SHARE_PCM=0.5` from `config.py`; the PCM now
   supplies ~50% of overnight delivery, tank sensible heat the rest. See Stage 3 above.
4. **~~`GHI_mean` enters the clustering matrix carrying the ERA5 GHI anomaly~~ RESOLVED** — the
   deaccumulation bug that caused the anomaly is fixed (see `04_PHASE_2_AUDIT.md` Part A.3).
5. **~~`RH_mean` and `wind_mean` are taken from the ERA5 side despite Tier-2 equivalents existing~~
   RESOLVED, but not by adding `CANON_MAP` entries (they already existed)** — the real bug was a
   `_proxy`-suffix naming mismatch in the Tier-1 fallback columns, now fixed. Both are canonical
   NASA POWER Tier-2 values for every point in this run (100% Tier-2 coverage).
6. **~~`int_wind_x_TaMinusTsoil` is a rescaled duplicate of `wind_mean`~~ RESOLVED** — this term has
   been removed entirely; only 4 interaction terms remain (see Stage 4 above).
7. **`monsoon_index` uses JJAS while `SEASON_MAP` uses JJA** — unreconciled, and `monsoon_index` is
   in the clustering matrix.
8. **`Tm_target_C` is a zero-variance column in the clustering matrix.** Harmless but untidy.
9. **~~`elev_proxy` is built from the column most damaged by Phase 2's physical bounds~~ RESOLVED
   (2026-09).** `elevation_m` (real, from ERA5 geopotential) has replaced `elev_proxy`
   (pressure-derived) entirely — this signature index is no longer built from `era5_P_atm` at all,
   so the 850 hPa bound issue documented in `04_PHASE_2_AUDIT.md` Part B.8 (still open for the raw
   `era5_P_atm` column itself) no longer contaminates it.
10. **No Phase 3 output is committed**, so `pca_loadings.csv` cannot be examined from this
    repository. `NEXT_STEPS.md` used to ask the reader to "check how much weight `elev_proxy`
    carries" — that check has since been done and the result recorded (a balanced ~0.37 PC1 loading,
    not an outsized one) in this file and in `NEXT_STEPS.md` itself.

## Status

**COMPLETE.** The two-tier merge works as designed and demonstrably protected the clustering matrix
from the pipeline's largest data defect (the ERA5 GHI deaccumulation bug, since fixed). The
remaining open item from this phase is the unsourced `T_mains_est_C` mains-temperature offset — the
constant-`Tm_target`-causes-identical-results concern and the four "ERA5-side instead of Tier-2"
columns are both resolved (2026-09), per the numbered list above.


---

# Source File 6: 06_PHASE_4_AUDIT.md
Source: `docs/uttarakhand/06_PHASE_4_AUDIT.md`

# 06 — Phase 4 Audit: Climate Regime Clustering

**Scripts**: `05_cluster_uttarakhand.py` (single-state, **run**),
`05b_cluster_interactive.py` (explorer), `05_cluster_regions.py` (multi-state, **not run**)

**Status**: **COMPLETE at K = 4** (changed from K = 5 in 2026-10 — see "Choice of K" below).
Cluster assignments for all 45 points are recoverable from
`data/plots/objective1/02_climate_regime_map_folium.html`.

---

## Purpose and why a single-state script exists

`05_cluster_uttarakhand.py`'s docstring:

> `05_cluster_regions.py` was written for the ORIGINAL v3.0 scope: combine signature matrices from
> FOUR states … and cluster across all of them together. … You are working on Uttarakhand only
> right now. That cross-state comparison isn't required for Objective 1 to stand on its own: the
> objective is "cluster meteorological data and identify Top-2/Top-3 PCM candidates per climatic
> regime" — nothing in the objective statement requires those regimes to span multiple states.

The docstring names the regimes it expects to find within Uttarakhand: "the high-altitude
Himalayan belt around Chamoli/Pithoragarh vs. the Doon Valley around Dehradun vs. the Terai plains
around Udham Singh Nagar/Haridwar … elevation alone spans roughly 200-2000m of populated terrain
here." These are the script author's expectations, stated in prose — the pipeline does **not**
assign district names to clusters, and no committed artefact labels a cluster geographically.

## Inputs

`data/processed/signatures/climate_signature_uttarakhand.csv` — `04b`'s output, one row per point.

## Processing

### Algorithm choice: Gaussian Mixture, diagonal covariance — RESOLVED (was full, before this session)

```python
GaussianMixture(n_components=k, covariance_type="diag", random_state=42, n_init=5)   # selection
GaussianMixture(n_components=k, covariance_type="diag", random_state=42, n_init=10)  # final fit
```

The justification (repeated in `05_cluster_regions.py` and `README_PREPROCESSING.md`) is that
climate is a continuous gradient:

> the boundary between "high-hill" and "valley/plains" Uttarakhand is not a hard line, and a point
> near that boundary genuinely has partial membership in both. Soft membership probabilities are
> kept and are what Phase 5/6 should read for boundary points.

**RESOLVED — `covariance_type` changed from `"full"` to `"diag"`, WITH a documented justification
now present in the script.** The code's own comment: a full covariance matrix needs
`D*(D+1)/2` parameters per component; with the number of standardized signature dimensions and only
45 points total, full covariance is severely overdetermined — "exactly what caused every point's
`max_membership_prob` to saturate at 1.000 in the original run (soft clustering silently degenerating
to hard clustering)," per the in-code comment. Diagonal covariance assumes feature independence
after PCA and needs only `D` parameters per component — "the standard fix for high-dimensional,
low-sample-count GMM, and Tamil Nadu's own 133-point run made the same correction for the same
reason." See "Soft membership" below for what this fixes in practice.

### Model-selection configuration

```python
K_CANDIDATES = list(range(2, 11))                       # K = 2 … 10
K_OVERRIDE   = None                                     # None -> automatic K selection (2026-12)
SILHOUETTE_ACCEPT_LO, SILHOUETTE_ACCEPT_HI = 0.15, 0.40
RANDOM_STATE = 42
```

**K is no longer a hand-edited constant (changed 2026-12).** The script picks K itself with a
rank-sum vote (see "Choice of K" below). Before 2026-12 it used `K_FINAL = 4`, set by hand after
reading the metrics table. There is still a manual override for sensitivity checks: set
`K_OVERRIDE` at the top of the script, or run `python 05_cluster_uttarakhand.py --k N`. The
command-line flag wins over `K_OVERRIDE`. The run log prints the K actually used and where it came
from, e.g. `Automatic pick: K=4  |  Using K=4 (automatic)`.

The 0.15–0.40 band is explicitly wider than the 0.15–0.35 band used by the four-state script, with
the reason given inline: "no artificial between-state gaps inflating it here."

`README_PREPROCESSING.md` sets the expectation and the warning:

> Expected K for one state, and with only 45 points to work with: probably smaller than …
> realistically 2-4 (e.g. high-Himalaya vs. Doon Valley vs. Terai plains). With 45 points, be
> conservative about K: each additional cluster shrinks the average points-per-cluster fast, and a
> GMM fit on very few points per component gets unstable.

**The current run uses K = 4, the top of that recommended range** (the previous run used K = 5,
one above it). With 45 points that is an average of ~11 points per component; the smallest
component still has only 3.

### Feature matrix

`X = sig[[c for c in sig.columns if c.endswith("_z")]].fillna(median).values`

Only the `_z` (standardised) columns from `04b` are used. `lat`/`lon` are absent by construction —
`04b` dropped them from the clustering column list, and `05` re-prints the reason at run time:
"(lat/lon are NOT among these — never cluster on geography, plan v3.0 Section 6.2)."

There are **24** `_z` columns in the current `climate_signature_uttarakhand.csv` (git-ignored, read
locally). From `04b`'s `DROP_FROM_CLUSTERING` logic they comprise: the non-PCA canonical indices (`GHI_mean`, `kt_mean`, `kt_std`, `SAI`, `CCI`,
`cloudy_frac`, `DTR`, `GHI_daily_kWh`, `seasonality`, `HSI`, `wind_mean`, `monsoon_index`), the
constant `Tm_target_C`, `L_required_kJ_per_kg`, the 4 interaction terms, and `PC1…PCn`.

> **Note:** `Tm_target_C` is constant (57.0) across all 45 points, so `StandardScaler` emits a
> zero-variance column. It contributes nothing to the clustering but is not excluded.

### Model-selection outputs

Four metrics per K, written to `bic_selection_uttarakhand.csv`: `BIC`, `silhouette`,
`davies_bouldin`, `calinski_harabasz`, plus an `in_accept_band` boolean.

A K-Means comparison (`KMeans(n_clusters=k, random_state=42, n_init=10)`, silhouette only) is
written to `kmeans_comparison_uttarakhand.csv`, to answer "the 'why not K-Means' question with a
number instead of an assertion."

Both CSVs live under the git-ignored `data/processed/clustering/`; their current contents (read
locally, 2026-10) are reproduced in the next section. `data/plots/verify_clustering/01_elbow_curves.png`
now renders the same four curves in the same feature space (see "Choice of K").

### Choice of K — K = 4 (2026-10)

`bic_selection_uttarakhand.csv` (GMM, `diag`, `n_init=5`) and `kmeans_comparison_uttarakhand.csv`:

| K | BIC | Silhouette | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | K-Means silhouette |
|---|---|---|---|---|---|
| 2 | 308.6 | 0.263 | 1.063 | 12.4 | 0.252 |
| 3 | 31.9 | 0.300 | 1.286 | 16.0 | 0.338 |
| **4** | **−898.1** | **0.362** | **0.939** | **28.7** | 0.376 |
| 5 | −1045.8 | 0.279 | 1.347 | 24.7 | 0.380 |
| 6 | −2905.7 | 0.303 | 1.205 | 23.7 | 0.320 |
| 7 | −1157.4 | 0.342 | 1.016 | 26.5 | 0.343 |
| 8 | −3885.2 | 0.318 | 0.913 | 20.5 | 0.356 |
| 9 | −4360.8 | 0.315 | 0.963 | 18.8 | 0.365 |
| 10 | −4821.4 | 0.322 | 1.004 | 21.4 | 0.375 |

Every K is inside the 0.15–0.40 silhouette band, so the band does not discriminate. The decision
rests on the other evidence:

- **K = 4 has the best silhouette and Calinski-Harabasz of K = 2…10** and the second-best
  Davies-Bouldin (0.939 vs 0.913 at K = 8, which would leave ~6 points per component).
- **K = 5 (the previous choice) is worse than K = 4 on all three** internal metrics.
- **BIC is not used**: with diagonal covariance and only 45 points it keeps falling to K = 10 and
  never reaches a minimum — the usual over-fitting behaviour of BIC at small N.
- **K = 3 vs K = 4 is close and was checked explicitly.** With `n_init=10` (as in the final fit)
  K = 3 reaches silhouette 0.363 and DB 0.80, so on those two metrics it ties or beats K = 4.
  K = 4 was kept because (a) K = 3 is exactly K = 4 with Clusters 0 and 1 merged into one 33-point
  cluster (Ta_mean ~24.7 °C plains vs ~20.5 °C mid-hills, ~770 m mean elevation apart);
  (b) K = 4 is more stable across seeds — over 20 seeds silhouette 0.363 ± 0.004 vs 0.359 ± 0.014
  for K = 3, and DB 0.938 ± 0.001 vs 0.822 ± 0.107; (c) on 100 refits of random 80 % subsamples the
  adjusted Rand index against the full-data labels is mean 0.90 / 10th percentile 0.67 for K = 4,
  vs 0.85 / 0.36 for K = 3 and 0.68 / 0.50 for K = 5.

#### Automatic selection rule (2026-12)

`select_k()` in `05_cluster_uttarakhand.py` turns the reasoning above into a fixed rule:

1. Only K values whose silhouette is inside the 0.15–0.40 accept band are eligible (all of them
   here; if none were, every K would be eligible).
2. Each eligible K is ranked on silhouette (higher is better), Davies-Bouldin (lower is better) and
   Calinski-Harabasz (higher is better).
3. The three ranks are summed. The lowest sum wins; a tie goes to the smaller K.

BIC is not used, for the reason given above. The vote is written to `k_vote_uttarakhand.csv`:

| K | Silhouette rank | DB rank | CH rank | Rank sum |
|---|---|---|---|---|
| **4** | **1** | 2 | **1** | **4** |
| 7 | 2 | 5 | 2 | 9 |
| 8 | 4 | 1 | 6 | 11 |
| 10 | 3 | 4 | 5 | 12 |
| 9 | 5 | 3 | 7 | 15 |
| 6 | 6 | 7 | 4 | 17 |
| 5 | 8 | 9 | 3 | 20 |
| 3 | 7 | 8 | 8 | 23 |
| 2 | 9 | 6 | 9 | 24 |

The rule selects **K = 4**, the same K as the earlier manual choice, so the clustering and every
downstream result are unchanged. The seed and subsample stability checks above are not part of the
rule; they remain supporting evidence for K = 4.

What is still fixed by hand is the rule itself: the K = 2…10 range, the 0.15–0.40 band and equal
weight for the three metrics.

So K = 4 is the most internally consistent and the most stable choice for this data. That
Uttarakhand gets one more regime than the other states (K = 3) is consistent with its far larger
climatic range (~25 °C plains to ~14 °C high Himalaya, ~320 m to ~2,200 m mean elevation); K is
chosen per state from its own data, not fixed across states.

### Final fit and outputs

```python
K_FINAL      = --k flag, else K_OVERRIDE, else auto_k   # = 4 (automatic)
k_final_safe = min(K_FINAL, len(X) - 1)      # = 4
gmm_final    = GaussianMixture(4, covariance_type="diag", random_state=42, n_init=10)
hard_labels  = gmm_final.fit_predict(X)
soft_probs   = gmm_final.predict_proba(X)
```

| Output file | Contents |
|---|---|
| `bic_selection_uttarakhand.csv` | K = 2…10 × {BIC, silhouette, DB, CH, in_accept_band} |
| `kmeans_comparison_uttarakhand.csv` | K = 2…10 × K-Means silhouette |
| `k_vote_uttarakhand.csv` | eligible K × {metrics, rank_silhouette, rank_davies_bouldin, rank_calinski_harabasz, rank_sum}, sorted best first (added 2026-12) |
| `cluster_assignments_uttarakhand.csv` | `point_id, lat, lon, population, cluster_id, max_membership_prob, prob_cluster0…3` |
| `cluster_profiles_uttarakhand.csv` | one row per cluster: `cluster_id, n_points, total_population_covered`, plus the **population-weighted mean** of every non-`_z` numeric signature column |
| `data/plots/clustering/cluster_map.png` | lon/lat scatter coloured by `cluster_id`, annotated `C0…C3` |

Population weighting uses `np.average(g[col], weights=g["population"])`, falling back to an
unweighted mean if the weight sum is zero.

`cluster_profiles_uttarakhand.csv` is what `07_feasibility_filter.py` and
`09_recommendation_cards.py` read. Because `profile_cols` is "everything not
`point_id`/`cluster_id` and not ending `_z`", it carries `Tm_target_C` and `L_required_kJ_per_kg`
through — which is exactly what `07` checks for and errors on if absent.

---

## Observed results (current run, K = 4)

Read directly from the current `cluster_assignments_uttarakhand.csv` and
`cluster_profiles_uttarakhand.csv` (2026-10). This replaces the earlier K = 5 tables (sizes
7/3/9/10/16, and before that 12/9/3/7/14), which are superseded.

### Cluster assignments (all 45 points)

Recovered from `cluster_assignments_uttarakhand.csv` (also visible in the popups of
`data/plots/objective1/02_climate_regime_map_folium.html`):

| Cluster | n_points | Member `point_id`s (UKP_…) |
|---|---|---|
| **0** | **10** | 0001, 0003, 0009, 0010, 0012, 0013, 0014, 0016, 0017, 0034 |
| **1** | **23** | 0004, 0005, 0006, 0007, 0015, 0018, 0019, 0020, 0022, 0027, 0028, 0029, 0030, 0031, 0032, 0035, 0037, 0038, 0039, 0042, 0043, 0044, 0045 |
| **2** | **9** | 0002, 0008, 0011, 0021, 0024, 0025, 0026, 0033, 0036 |
| **3** | **3** | 0023, 0040, 0041 |

Clusters 2 and 3 have exactly the same members as the corresponding clusters of the earlier runs —
they are robust to the choice of K. Moving from K = 5 only re-partitions the remaining 33 points
into a warm-plains cluster (0) and a mid-hill cluster (1).
`data/plots/verify_clustering/06_cluster_sizes.png` shows 10 / 23 / 9 / 3 (max/min ratio 7.67).

### Population and geographic extent per cluster

| Cluster | n | Population covered | Share | Latitude range (mean) | Longitude range (mean) | Mean elevation |
|---|---|---|---|---|---|---|
| 0 | 10 | **3,700,876** | 35.3 % | 28.875 – 29.875 (29.400) | 77.875 – 79.875 (78.700) | ~323 m |
| 1 | 23 | **3,993,013** | 38.1 % | 29.125 – 30.625 (29.625) | 77.875 – 80.125 (79.375) | ~1,090 m |
| 2 | 9 | **2,451,044** | 23.4 % | 30.125 – 30.625 (30.292) | 78.125 – 78.875 (78.486) | ~1,299 m |
| 3 | **3** | **330,780** | 3.2 % | 30.125 – 30.375 (30.292) | 79.125 – 79.375 (79.292) | ~2,219 m |
| **Total** | **45** | **10,475,711** | 100 % | | | |

(Mean elevation is the population-weighted `elevation_m` from the cluster profiles.)
Cluster 3 is the smallest by both point count (3) and population (3.2 %), and is the most spatially
compact — a 0.25° × 0.25° neighbourhood around 30.25° N, 79.25° E.

### Climate profile per cluster (population-weighted means)

From `cluster_profiles_uttarakhand.csv` (exact values, not read off a chart):

| Index (Tier-1 proxy) | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| `Ta_mean_proxy` (°C) | **24.7** | 20.5 | 19.2 | **13.8** |
| `Ta_p95_proxy` (°C) | 32.4 | 27.3 | 25.8 | 20.7 |
| `Ta_p05_proxy` (°C) | 13.4 | 10.6 | 9.3 | 4.4 |
| `DTR_proxy` (K) | 8.0 | 7.5 | 7.8 | 7.2 |
| `GHI_mean` (W/m², noon) | 704.6 | 684.0 | 687.8 | 666.0 |
| `GHI_daily_kWh_proxy` (kWh/m²/day) | 5.51 | 5.34 | 5.36 | 5.18 |
| `L_required_kJ_per_kg` | 118 | 132 | 138 | 178 |
| `HSI` | 19.0 | 21.7 | 19.2 | 15.0 |

The temperature ordering is monotone and coherent: **C0 (warmest) > C1 > C2 > C3 (coldest)**,
spanning ~11 K of mean-temperature separation, reproduced in `Ta_p95` and `Ta_p05` and mirrored by
a monotone rise in elevation (~323 → 1,090 → 1,299 → 2,219 m). Combined with the geographic
extents above — C0 southernmost, C3 a compact high-elevation pocket — the partition is internally
consistent with an elevation/latitude gradient, even though lat/lon/elevation are not clustering
inputs.

> **The source files do not assign geographic names to the clusters.** No committed artefact in
> `era5-uttarakhand/` labels a cluster as "Terai", "Doon Valley" or "high Himalaya". Descriptions
> such as "warm plains" (C0) or "high Himalaya" (C3) in a write-up are interpretation added on top
> of the pipeline, based on the elevation and temperature columns above.

> **`GHI_mean` is the one solar column with no Tier-2 (NASA POWER) override.** It is ERA5 noon GHI;
> the magnitude anomaly it used to carry (`04_PHASE_2_AUDIT.md` Part A.3) was fixed in 2026-09, so the
> values above are correct-magnitude ERA5 values.

### Soft membership — effectively hard at K = 4

Under the old `covariance_type="full"` fit every point's `max_membership_prob` was 1.000. After
switching to `"diag"`, the K = 5 run showed a range of 0.9978–1.0000 (2 points below 1.000).
**At K = 4, every one of the 45 points has `max_membership_prob` = 1.000** — the four regimes are
well separated relative to only 45 points, so the partition is effectively hard. The
soft-clustering rationale in the docstring ("a point near that boundary genuinely has partial
membership in both") does not materialise for this run: `prob_cluster0…3` carries no usable
boundary information, and `05b_cluster_interactive.py`'s boundary-ring feature
(`max prob < 1.5/K`) highlights no points.

### Silhouette

`data/plots/verify_clustering/02_silhouette_plot.png` for the saved K = 4 labels. Since 2026-10
`verify_02_clustering.py` uses the same `_z`-only feature matrix and `diag` covariance as
`05_cluster_uttarakhand.py`, so its numbers now match `bic_selection_uttarakhand.csv`. (Before
that it re-standardised every numeric column — raw, `_proxy`, `_true` and `_z` duplicates — and
used `full` covariance, which produced curves that appeared to favour K = 5.)

| Metric | Value |
|---|---|
| Average silhouette (saved labels) | **0.362** |
| Davies-Bouldin / Calinski-Harabasz | 0.939 / 28.7 |
| Reference threshold drawn on the plot | 0.400 |
| Per-cluster avg/min silhouette | C0: avg 0.33, min 0.11; C1: avg 0.27, min −0.02; C2: avg 0.55, min 0.46; C3: avg 0.65, min 0.50 |

0.362 falls inside `05_cluster_uttarakhand.py`'s accept band of **0.15–0.40** — the script's own
guidance is that a HIGHER silhouette at only 45 points would suggest an over-simplified
signature, not a better result. Only Cluster 1 (the large mid-hill cluster) has a point with a
(marginally) negative silhouette; Clusters 2 and 3 are cleanly separated.

---

## What is absent from Phase 4

| Component | Status |
|---|---|
| Bootstrap / ARI cluster-stability analysis | **Not in the pipeline.** No resampling appears in `05_cluster_uttarakhand.py`; a one-off subsample check (100 × 80 %) was run by hand for the K choice — ARI mean 0.90 at K = 4 — but it is not a committed script. |
| Fitted-model persistence (`joblib` scaler + GMM) | **Not implemented.** Neither `04b`'s `StandardScaler` nor `05`'s fitted `GaussianMixture` is saved; re-running Phases 5–8 requires re-fitting. |
| `sklearn_version` recorded in outputs | **Not implemented.** |
| Canonical cluster relabelling (e.g. by ascending latitude) | **Not implemented.** Cluster IDs come straight from `GaussianMixture.fit_predict` and are stable only because `random_state=42` is fixed. |
| External climate classification (Köppen-Geiger, NBC/ECBC) | **Not implemented.** The K = 4 partition rests entirely on internal statistics. |
| Automatic K selection | **Implemented (2026-12)** — rank-sum vote over silhouette / DB / CH inside the silhouette band (`select_k()`); picks K = 4. Manual override via `K_OVERRIDE` or `--k`. |

---

## `05_cluster_regions.py` — multi-state, not run

Present but inert. `REGION_FILES` maps `"Uttarakhand"` to this pipeline's own signature file and
`"Rajasthan"` to `../era5-rajasthan/data/processed/signatures/climate_signature_rajasthan.csv`.
`main()` returns early with "Fewer than 2 regions available yet" unless at least two files load.

Its own settings differ from the single-state script: `K_CANDIDATES = range(3, 13)`,
`K_FINAL = 6`, silhouette band 0.15–0.35, and it **re-standardises across the combined matrix**
before fitting. Its output filenames (`point_fingerprints.csv`, `bic_selection.csv`,
`cluster_assignments.csv`, `cluster_profiles.csv`) are un-suffixed, and its `cluster_profiles.csv`
is **not** the file `07`/`09` read.

The docstring cites plan **v2.0 §7** while every other Phase 2–8 script cites v3.0 — a visible
version lag in an unrun file.

---

## `05b_cluster_interactive.py` — explorer

Reads `cluster_assignments_uttarakhand.csv`, `cluster_profiles_uttarakhand.csv` and
`bic_selection_uttarakhand.csv`; writes Folium/Plotly HTML to
`data/plots/clustering/interactive/`. Features per the docstring: a cluster map whose popups
show the full soft-membership probability vector with boundary points (max membership below
`1.5/K`) drawn with a faint ring, a grouped-bar comparison of population-weighted profiles, a
population-share pie per regime, and BIC/silhouette K-selection curves.

**Its output directory is under the git-ignored `data/processed/` tree, so none of it is present in
this repository.**

---

## Literature support

**None present in the source files.** `05_cluster_uttarakhand.py` cites plan v3.0 §6.2;
`05_cluster_regions.py` cites plan v2.0 §7 for the GMM-over-K-Means rationale and the silhouette
band. No external reference for Gaussian Mixture models, BIC model selection, silhouette,
Davies-Bouldin or Calinski-Harabasz appears anywhere in `era5-uttarakhand/`. See
`13_LITERATURE_MAPPING.md`.

## Validation

| Check | Result |
|---|---|
| lat/lon excluded from the clustering matrix | **Confirmed** — dropped by `04b`, re-announced by `05` at run time |
| K selected from a four-metric table | **Implemented, automatic since 2026-12** — rank-sum vote picks K = 4 (best on silhouette and CH, second on DB; table above) |
| K-Means reported as a comparison | **Implemented** — K-Means silhouette 0.376 at K = 4 |
| Silhouette inside the stated accept band | **PASS** — 0.362 in [0.15, 0.40] |
| Clusters spatially coherent | **PASS** — geographically contiguous despite geography being excluded |
| Cluster profiles population-weighted | **Confirmed** — `np.average(..., weights=population)` |
| Bootstrap stability | **Checked once by hand** (ARI mean 0.90, 10th pct 0.67); not part of the pipeline |
| External classification agreement | **Absent** |

## Problems / risks

1. **K = 4 is at the top of the source files' own recommendation.** `README_PREPROCESSING.md`
   says "realistically 2-4" for a 45-point single-state fit. K = 4 is inside that range (the
   previous K = 5 was not), but Cluster 3 still has only 3 points.
2. **Soft membership is 1.000 for every point**, so the stated methodological reason for choosing
   GMM over K-Means is not realised in this run. This should be reported, not left implicit.
3. **Stability evidence is not part of the pipeline.** The K = 4 choice is backed by the four-metric
   table, a 20-seed spread check and a one-off subsample ARI check (all reported above), but none
   of these is a committed, re-runnable script and there is no external classification.
4. **Cluster ID stability depends solely on `random_state=42`.** There is no canonical relabelling
   step, so any change to the signature matrix, sklearn version, or seed can permute cluster IDs
   and silently invalidate the `cluster_id`-keyed joins in `07`, `08` and `09` — none of which
   verify provenance.
5. **Cluster 3 is a 3-point regime carrying 3.2 % of population.** Every per-cluster statistic for
   it — profile means, survivor counts, MCDM ranks — rests on three sampling points.
6. **`Tm_target_C` enters the clustering matrix as a zero-variance column.** Harmless but untidy.
7. **`GHI_mean` is the one solar column the Tier-2 repair does not cover** — it is ERA5-only noon GHI.
   The magnitude anomaly it used to carry was fixed in 2026-09; what remains is that it is not
   cross-checked against NASA POWER the way the other solar indices are.

## Status

**COMPLETE.** The clustering is methodologically well argued (soft clustering for a continuous
gradient, geography excluded, four selection metrics plus a K-Means control, population-weighted
profiles) and the result is spatially coherent with a monotone temperature ordering — a genuine
positive finding given that latitude and longitude were excluded from the fit. The open items are
the 3-point Cluster 3, stability evidence that is not yet a committed script, and the unrealised
soft membership.


---

# Source File 7: 07_PHASE_5_AUDIT.md
Source: `docs/uttarakhand/07_PHASE_5_AUDIT.md`

# 07 — Phase 5 Audit: PCM Database & Feasibility Filtering

**Scripts**: `PCM_data/PCM_data/01_preprocess.py`, `06_build_pcm_database.py`,
`07b_charging_feasibility.py` (optional), `07_feasibility_filter.py`

**Status**: **COMPLETE.** The PCM source CSVs are among the very few data files actually committed
in `era5-uttarakhand/`, so this phase is the most directly verifiable in the whole pipeline.

---

## PCM property cleaning — `PCM_data/PCM_data/01_preprocess.py`

### Method

MICE (chained-equation) imputation with a **Random Forest per column**, refined by **Predictive
Mean Matching**, so "every filled value is a REAL, previously-measured value donated from the most
physically-similar PCM — never a synthetic average."

```python
IN_PATH      = data/PCM_Properties_55records_42_70C_dense.csv
OUT_LEAN     = data/PCM_Properties_cleaned_mice_pmm.csv
OUT_DETAILED = data/PCM_Properties_cleaned_mice_pmm_detailed.csv
N_ITER       = 8      # MICE refinement rounds
N_DONORS     = 3      # PMM donor pool size per missing cell
RANDOM_STATE = 42
```

The design rationale targets a specific failure mode: several properties are missing across an
entire product line, so a naive nearest-neighbour fill has no donor. MICE+RF+PMM avoids it because
"the Random Forest for a given column trains ONLY on rows where that column is actually observed —
regardless of which product line they belong to", and PMM then ranks donors by closeness of *model
predictions*, not raw feature distance.

Every imputed numeric cell is donor-logged, "so cross-series borrowing can be verified directly in
the output rather than taken on faith."

> **Documentation lag:** the docstring's worked example describes a dataset of "10/10" Rubitherm RT
> rows and "8/8" Pluss savE/OM rows — an 18-row database. `IN_PATH` points at the 55-record file.
> The narrative is stale; the code paths are current.

### Diagnostics produced (committed)

`PCM_data/PCM_data/data/`:
- `01_missingness_before_after.png`
- `02_cross_series_donor_audit.png`
- `03_imputed_vs_reported_sanity.png`
- `04_correlation_heatmap.png`
- `05_imputation_provenance.csv` (168 KB — the per-cell donor log)

---

## `06_build_pcm_database.py` — candidate database

### Input path resolution

```python
INPUT_CSV = PROCESSED_DIR.parent.parent / "PCM_data" / "data" /
            "PCM_Properties_cleaned_mice_pmm_detailed.csv"
```

`PROCESSED_DIR` = `era5-uttarakhand/data/processed`, so `.parent.parent` = `era5-uttarakhand/`.
The resolved path is `era5-uttarakhand/PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv`
— which **exists** (34,909 bytes).

> `README.md` describes this as expecting "`PCM_data/` as a sibling folder **of this pipeline**",
> but the code resolves to a **child** folder of `era5-uttarakhand/`. The code is what runs; the
> README sentence is imprecise. Note also that the repository contains the file at **two** paths —
> `PCM_data/data/…` (the one `06` reads) and `PCM_data/PCM_data/data/…` (the cleaner's own output
> directory) — with identical size.

### Composition (verified directly against the committed CSV)

**55 rows × 59 columns.**

| Manufacturer | Rows |
|---|---|
| Literature | **24** |
| Rubitherm Technologies | 14 |
| Pluss Advanced Technologies | 7 |
| PureTemp | 5 |
| PCM Products Ltd. | 4 |
| CrodaTherm | 1 |
| **Total** | **55** |

31 manufacturer rows + 24 literature rows — exactly as `06`'s docstring claims.

| `pcm_type` | Rows |
|---|---|
| Organic (RT-line) | 14 |
| Organic n-alkane | 11 |
| Organic | 7 |
| Organic PCM | 5 |
| Organic fatty acid | 4 |
| Organic bio-based PCM | 4 |
| Organic/composite blend | 3 |
| Organic blend | 3 |
| Organic/polymer blend | 2 |
| Organic commercial PCM | 1 |
| Organic/eutectic composite | 1 |

**Every row is organic.** There are no salt hydrates, no eutectic salts, and no inorganic PCMs of
any kind in the Uttarakhand database. This has a direct consequence in `07`: `corrosion_class` is
derived as `"check_manually" if "Inorganic" in pcm_type else "low_organic"`, so it evaluates to
`low_organic` for all 55 rows and carries zero discriminating information.

### Property ranges (verified)

| Property | Range across the 55 rows |
|---|---|
| `Tm_melting` | **40.5 – 70.0 °C** |
| `latent_heat_melting` | **128 – 260 kJ/kg** |
| Rows inside the 42–70 °C absolute band | **54 of 55** (one row at 40.5 °C falls below) |
| Rows inside the [52, 65] °C melting window at `Tm_target = 57` | **29** |
| `cycles_tested_status` = "Reported by manufacturer" | **7** |
| `cycles_tested_status` = "Estimated via MICE-RF-PMM" | **48** |
| `flammability` = "Yes" | 45 |
| `flammability` = "No" | 10 |

### Imputation footprint (verified from the `*_imputed` flag columns)

**618 of 1,045** flagged property cells (55 rows × 19 flagged properties) were imputed — **59.1 %**.
**All 55 rows** carry at least one imputed property, so `any_property_imputed` is `True` for every
candidate.

| Property | Rows imputed | Property | Rows imputed |
|---|---|---|---|
| `Tm_melting` | **0** | `TC_liquid` | 34 |
| `latent_heat_melting` | **3** | `TC_solid` | 39 |
| `density_solid` | 14 | `TC_both` | 36 |
| `density_liquid` | 14 | `cycles_tested` | 48 |
| `Cp_liquid` | 22 | `flammability` | 48 |
| `Cp_solid` | 24 | `appearance` | 48 |
| `Tm_freezing` | **29** | `volume_expansion` | 48 |
| `Tm_nucleation` | 54 | `max_op_temp` | 34 |
| `latent_heat_freezing` | 43 | `flash_point` | 39 |
| `heat_storage_Wh_kg` | 41 | | |

This is the single most important caveat for Phases 5 and 6:

- **`Tm_melting` is never imputed** (0/55) and **`latent_heat_melting` is imputed for only 3/55** —
  the two properties that drive the melting-window filter and the latent-heat floor are almost
  entirely measured.
- **`TC_W_mK` — an MCDM ranking criterion — is derived as `(TC_liquid + TC_solid)/2`, and those two
  columns are imputed for 34 and 39 of 55 rows respectively.**
- **`cycles_confidence` — another MCDM ranking criterion — derives from `cycles_tested`, imputed
  for 48 of 55 rows.**
- **`supercooling_K = Tm_C − Tm_freezing_C` — a feasibility filter — depends on `Tm_freezing`,
  imputed for 29 of 55 rows.**
- **`rho_H_MJ_m3` — an MCDM criterion — depends on `density_solid`/`density_liquid`, imputed for
  14 of 55 rows.**

### Column mapping and derived properties

```python
out["Tm_C"]                = df["Tm_melting"]
out["latent_heat_kJ_kg"]   = df["latent_heat_melting"]
out["TC_W_mK"]             = (df["TC_liquid"] + df["TC_solid"]) / 2.0   # prefers per-phase
                                                                        # average over TC_both
out["supercooling_K"]      = out["Tm_C"] - out["Tm_freezing_C"]
out["n_properties_imputed"]= df[[c + "_imputed" for c in IMPUTABLE_PROPS]].sum(axis=1)
out["any_property_imputed"]= out["n_properties_imputed"] > 0
out["source"]              = "literature_MICE_RF_PMM_completed"      if manufacturer=="Literature"
                             else "manufacturer_datasheet_MICE_RF_PMM_completed"

rho_H_MJ_m3      = density_solid.fillna(density_liquid) * latent_heat_kJ_kg / 1000
Cp_avg_kJ_kgK    = mean of Cp_liquid/Cp_solid with mutual fillna
cycles_confidence= log1p(cycles_tested) / log1p(max_cycles)          # NaN where cycles unknown
in_absolute_band = Tm_C.between(42.0, 70.0)
corrosion_class  = "check_manually" if "Inorganic" in pcm_type else "low_organic"
```

Family labels are assigned from `manufacturer` (Rubitherm RT, PLUSS savE, PCM Products, PureTemp,
CrodaTherm) or, for literature rows, from `pcm_type` (n-Alkane, Fatty acid, Composite, Blend,
Polymer blend, Eutectic composite, Organic PCM, Bio-based PCM, Commercial PCM, Organic, and
"Organic (RT-line)" -> Rubitherm RT).

### Output

`data/processed/pcm/pcm_database_uttarakhand.csv`, sorted by `Tm_C`. Git-ignored — not committed.

---

## `07b_charging_feasibility.py` — optional regime-dependent Tm cap

### What it is for

The docstring is unusually candid, and the honesty note belongs in any write-up verbatim:

> This is a **HEURISTIC PROXY, not a real collector thermal model.** A rigorous version needs the
> cluster's 5th-percentile daily insolation fed through an actual collector efficiency curve
> (`eta_th = F_R[S − U·(T_in − T_amb)/G]` …) — that's Phase 7 territory, not something to
> improvise here under deadline pressure.

Its purpose is to break the constant-`Tm_target` degeneracy: "without it, every cluster shares the
same constant Tm_target and the same feasibility window, so every cluster gets an identical
survivor list (see 07's output — you'll have seen this if you ran it before this script)."

### Method — CONFIRMED BUG, RESOLVED (2026-09)

```python
REFERENCE_GOOD_DAY_TEMP_C = 70.0     # stated assumption, not measured
MIN_ACHIEVABLE_TEMP_C     = 42.0
POOR_DAY_Z                = 1.28     # ~5th percentile under a normal approximation

poor_day_kt        = (kt_mean - 1.28 * kt_std).clip(lower=0.05)
reliability_ratio  = (poor_day_kt / kt_mean).clip(0, 1)      # <-- THE BUG (see below)
achievable_temp    = 42 + reliability_ratio * (70 - 42)
Tm_target_C_regime_capped = min(Tm_target_C, achievable_temp)
```

**This formula was, in fact, run — this section's own inference below ("evidence points to not
run") was the closest possible diagnosis without seeing the actual numbers, but the real cause was
different.** `reliability_ratio = poor_day_kt / kt_mean` algebraically collapses to
`1 - Z*(kt_std/kt_mean)` — a coefficient-of-variation measure depending only on each cluster's
*relative* day-to-day scatter, not its *absolute* clearness level. `kt_mean`'s absolute value
cancels out of the ratio almost entirely, so `achievable_temp` landed within ~1C of the same value
for every cluster regardless of how sunny or cloudy it actually was — which is exactly why the
script always printed "0/5 clusters where the regime cap actually lowers Tm_target," every time it
was run, not because it wasn't run. **Fixed** by using `poor_day_kt` directly instead of the ratio:
`achievable_temp = 42 + poor_day_kt * (70 - 42)`. In the current K = 4 run, **2/4 clusters** get a
real, differentiated cap: **Cluster 2 → 56.51 °C** (`poor_day_kt` 0.518) and **Cluster 3 → 55.16 °C**
(`poor_day_kt` 0.470, the high-elevation cluster). Clusters 0 and 1 (`poor_day_kt` 0.607 / 0.565)
stay at 57.0 °C.

The 70 °C ceiling is described as "a generic collector-physics ceiling, not a Uttarakhand-specific
number", cited as "roughly consistent with Al-Mamun2023's cited FPC 25-100C operating band". This
is the **only substantive external literature citation anywhere in `era5-uttarakhand/`'s pipeline
code**.

The script also records an explicit Uttarakhand-specific reasoning step: "if anything, this state's
higher-altitude clusters see LESS reliable clear-sky access than the plains (more cloud/fog
persistence, not less), which is exactly what kt_mean/kt_std already capture per cluster."

### Side effect

It **overwrites `cluster_profiles_uttarakhand.csv` in place**, adding `poor_day_kt_estimate` and
`Tm_target_C_regime_capped`. `07_feasibility_filter.py` then silently prefers the capped column if
present:

```python
tm_target = (prof["Tm_target_C_regime_capped"]
             if "Tm_target_C_regime_capped" in prof.index else prof["Tm_target_C"])
```

**RESOLVED (2026-09) — `07b` WAS being run; the inference above was the best possible read of the
symptom, but the actual cause was the normalization bug described above, not a skipped step.** Now
that the bug is fixed, `Tm_target_C_regime_capped` genuinely differs from `Tm_target_C` for
Clusters 2 and 3, and `07`'s survivor set for Cluster 3 differs from the others (see
"Survival rate" below).

---

## `07_feasibility_filter.py` — the feasibility filter

### Why filtering precedes ranking

> This matters because MCDM is compensatory — a PCM with an unreachable melting point but great
> latent heat can still score well in TOPSIS and be physically useless. Filtering first prevents
> that.

### Constants

```python
ABSOLUTE_TM_MIN, ABSOLUTE_TM_MAX  = 42.0, 70.0
WINDOW_LOWER_OFFSET, WINDOW_UPPER_OFFSET = 5.0, 8.0
LATENT_HEAT_FRACTION = 0.7   # RESOLVED (2026-09): now imported from config.py rather than
                             # hardcoded locally (was numerically identical either way; removes
                             # future drift risk if config.py's value ever changes)
CYCLES_FLOOR         = 300
SUPERCOOLING_MAX_K   = 8.0
MIN_SURVIVORS, MAX_RELAX_STEPS, RELAX_STEP_K = 5, 4, 2.0
```

### Filters actually applied

| # | Filter | Rule | Missing-data policy |
|---|---|---|---|
| 1 | Melting window | `Tm` in `[Tm_target − 5, Tm_target + 8]` -> **[52, 65] °C** at `Tm_target = 57` | — |
| 2 | Absolute band | `Tm` in `[42, 70] °C` | — |
| 3 | Latent-heat floor | `L >= 0.7 × L_required` for that cluster | — |
| 4 | Cycling stability | `cycles_tested >= 300` where reported | **retained and flagged** where unknown — "absence of data is not evidence of failure" |
| 5 | Supercooling veto | `abs(supercooling_K) <= 8 K` where known | NaN passes through flagged, not excluded |

### Filters explicitly NOT applied (from the script's own docstring)

> NOT applied (need data this project doesn't have yet — flagged as future work, not silently
> skipped):
> - Charging feasibility at the cluster's 5th-percentile insolation day (needs a full daily GHI
>   percentile per cluster, not just the mean in `cluster_profiles_uttarakhand.csv`)
> - Corrosion veto against cluster HSI 75th percentile (needs a real `corrosion_class` per PCM;
>   the database currently only distinguishes "low_organic" vs "check_manually" for the one
>   inorganic PCM)
> - Safety exclusion (no toxicity data in the current database)

Note the parenthetical about "the one inorganic PCM": the 55-row database this pipeline actually
consumes contains **zero** inorganic rows, so even that residual distinction is inert.

### Auto-relaxation

If a cluster keeps fewer than `MIN_SURVIVORS = 5`, the melting window is widened by
`RELAX_STEP_K = 2 K` and retried, up to `MAX_RELAX_STEPS = 4` (i.e. up to +8 K). If a cluster keeps
more than 25, that is reported but **not** narrowed — "Phase 6's ranking is what should separate
them."

Status reported per cluster: `OK` for 5–25 survivors, `LOW` for < 5, `HIGH` for > 25.

### Output shape — an important detail

`07` writes **every** PCM × cluster row, not just survivors:

```python
result = filter_cluster(pcm_db, tm_target, l_required, window_relax=relax)   # all 55 rows
result.insert(0, "cluster_id", cid); …; all_rows.append(result)
full = pd.concat(all_rows, ignore_index=True); full.to_csv(OUT_FILE)
```

`feasibility_survivors_by_cluster.csv` therefore contains **55 × 4 = 220 rows**, each carrying
per-filter booleans (`pass_melting_window`, `pass_absolute_band`, `pass_latent_heat`,
`pass_cycling`, `pass_supercooling`), the aggregate `passes_all`, and the window bounds
(`window_lo`, `window_hi`, `window_relax_applied`, `latent_heat_floor_used`).

The docstring calls this "the per-filter pass/fail detail kept alongside for your methodology
section's survivor-count table" — a deliberate design choice. **Consumers must filter on
`passes_all`.** `08_mcdm_ranking.py`, `09_recommendation_cards.py`,
`generate_objective1_plots.py`'s `p05()` and `verify_03_feasibility.py` all do now (see
`11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`).

---

## Observed Phase 5 results

### Confirmed from committed artefacts

`data/plots/verify_feasibility/06_feasibility_summary.png` (current K = 4 run):

```
Total survivors: 117
Clusters: 4
Avg survivors/cluster: 29.2
  Cluster 0: 29   Cluster 1: 29   Cluster 2: 29   Cluster 3: 30
```

`verify_03_feasibility.py` now filters on `passes_all`, so these are true survivor counts. (An
early capture of this plot showed 55 per cluster because it counted every row including failures.)
`objective1/05_pcm_survivors_per_cluster_interactive.html` also filters on `passes_all` and shows 29/29/29/30.

### Reproduced survivor count

The four filters that do not depend on the un-committed `L_required` can be reproduced exactly
against the committed PCM CSV. Applying `Tm` in [52, 65] **and** `Tm` in [42, 70] **and**
`abs(Tm_melting − Tm_freezing) <= 8 K` **and** `cycles_tested >= 300`:

**29 candidates survive** for the Tm_target = 57 °C clusters (0 and 1). No candidate in the
[52, 65] °C window fails on either supercooling or cycling — every one of the 29 window-passers
passes all four. Cluster 2 (window [51.51, 64.51] °C) keeps the same 29; Cluster 3 (window
[50.16, 63.16] °C) differs — see below.

> **Floating-point fix (2026-10).** `Tm_target_C` in `cluster_profiles_uttarakhand.csv` is a
> population-weighted mean of the constant 57.0, so it comes back as 57.00000000000001 or
> 56.99999999999999 depending on the cluster's weights. Before the fix, `07` compared `Tm` against
> the unrounded window edge, so PlusICE A52 and n-Tetracosane (both `Tm` = 52.0) passed in one
> cluster and failed in another purely from rounding noise (in the K = 4 run, Cluster 0 showed 27
> survivors instead of 29). `filter_cluster()` now rounds the window edges to 6 decimals. This
> artefact was also present in earlier runs and is the most likely real cause of the
> "Cluster 3 (27 survivors)" difference previously attributed to its `L_required`.

The fifth filter, `L >= 0.7 × L_required`, is non-binding: the observed cluster `Ta_mean` medians
**RESOLVED — the ~63-82 kJ/kg L_required estimate below described the pre-2026-09-fix formula.**
`04b`'s current formula (see `05_PHASE_3_AUDIT.md` Stage 3) gives `L_required` in the
**~113-190 kJ/kg** range across the 45 points, and the 0.7x floor is **~79-133 kJ/kg**, while the
*minimum* latent heat in the whole 55-row database is 128 kJ/kg — the floor is largely, not
absolutely, non-binding now (a handful of low-latent-heat candidates near 128 kJ/kg could fail it
for the higher-`L_required` clusters). `08_mcdm_ranking.py`'s own diagnostic text still confirms
most candidates clear it: "every candidate's latent heat comfortably clearing L_required in every
cluster."

**29 survivors for Clusters 0/1/2; 30 for Cluster 3.** Since 29-30 > 25 in every case, `07` prints
status `HIGH` for all four clusters and the auto-relaxation never triggers
(`window_relax_applied = 0.0` throughout).

### The 29 surviving candidates

| Name | Manufacturer | Tm (°C) | L (kJ/kg) | Supercool (K) | Cycles |
|---|---|---|---|---|---|
| n-Tetracosane (C24) | Literature | 52.0 | 255 | 2.7 | 1368 |
| PlusICE A52 | PCM Products Ltd. | 52.0 | 220 | 2.8 | 1447 |
| Paraffin/Expanded graphite (92 % paraffin) | Literature | 52.2 | 170 | 3.0 | 2000 |
| PureTemp 53 | PureTemp | 53.0 | 225 | 1.9 | 1686 |
| Myristic acid (C14) | Literature | 53.0 | 199 | 1.8 | 1686 |
| RT54HC | Rubitherm | 53.5 | 200 | 0.0 | 1474 |
| n-Pentacosane (C25) | Literature | 54.0 | 238 | 3.4 | 1404 |
| RT55 | Rubitherm | 54.0 | 170 | −2.5 | 2000 |
| Myristic acid/NBR-1.0 | Literature | 54.1 | **128** | 4.9 | 2000 |
| Myristic acid/NBR-0.5 | Literature | 54.6 | 142 | 4.1 | 2000 |
| **savE® OM55** | Pluss | 55.0 | 188 | 1.0 | 2000 |
| Palmitic-stearic acid/Expanded graphite | Literature | 55.2 | 176 | 0.3 | 2000 |
| **n-Hexacosane (C26)** | Literature | 56.5 | **256** | 0.3 | 1404 |
| RT57HC | Rubitherm | 56.5 | 240 | 0.0 | 1404 |
| RT60 | Rubitherm | 58.0 | 160 | 0.0 | 2000 |
| **PureTemp 58** | PureTemp | 58.0 | 225 | −0.1 | 1620 |
| **PlusICE A58** | PCM Products Ltd. | 58.0 | 215 | −0.2 | 1581 |
| n-Heptacosane (C27) | Literature | 59.0 | 236 | −0.7 | 1404 |
| CrodaTherm 60 | CrodaTherm | 59.8 | 217 | −1.7 | 1533 |
| Palmitic acid/Expanded graphite (80/20) | Literature | 60.9 | 148 | 0.1 | 2000 |
| PureTemp 60 | PureTemp | 61.0 | 220 | −0.5 | 1695 |
| RT65 | Rubitherm | 61.5 | 150 | 0.0 | 2000 |
| **n-Octacosane (C28)** | Literature | 61.6 | 253 | −0.7 | 1581 |
| PlusICE A62 | PCM Products Ltd. | 62.0 | 205 | 0.0 | 1581 |
| RT62HC | Rubitherm | 62.5 | 230 | 0.5 | 1404 |
| Palmitic acid (C16) | Literature | 62.6 | 198 | 0.5 | 1695 |
| PureTemp 63 | PureTemp | 63.0 | 206 | 1.0 | 1510 |
| n-Nonacosane (C29) | Literature | 64.0 | 240 | 1.7 | 1404 |
| RT64HC | Rubitherm | 64.0 | 250 | 1.5 | 1404 |

Bold rows are those that appear in a Top-3 in Phase 6 for Clusters 0–2 (PureTemp 58, n-Octacosane (C28), PlusICE A58, savE® OM55, n-Hexacosane (C26)); Cluster 3's Top-3 (PureTemp 53, n-Hexacosane (C26), Myristic acid (C14)) is from its own 30-candidate set.

Survival rate: **29/55 = 52.7 %** of the database in Clusters 0–2 (30/55 = 54.5 % in Cluster 3). Against `VERIFICATION_METHODOLOGY.md`'s own success criterion of "10–50 % of candidates
survive (not too strict or loose)", this sits marginally above the upper bound.

**Per-cluster differentiation — partial.** `07b_charging_feasibility.py`'s regime-dependent Tm cap
had a normalization bug (dividing `poor_day_kt` by `kt_mean`, which erased the absolute-clearness
signal it needed) that made it a mathematical no-op; fixed in 2026-09. In the current K = 4 run:

- **Cluster 3** (`Tm_target` = 55.16 °C, 30 survivors) gains Paraffin/HDPE PCM2, Paraffin/HDPE PCM6
  and savE® OM48 (all below the 57 °C-based window) and loses RT64HC and n-Nonacosane (C29) (both
  `Tm` = 64.0 °C, above its 63.16 °C upper edge).
- **Cluster 2** (`Tm_target` = 56.51 °C) has a shifted window but the **same 29 survivors** as
  Clusters 0 and 1 — no database candidate has `Tm` in the 0.49 K slices that moved.
- **Clusters 0 and 1** have identical windows and identical survivor sets; only `L_required` differs
  (118 vs 132 kJ/kg) and the latent-heat floor does not bind for any survivor.

So feasibility filtering distinguishes the high-elevation regime (Cluster 3) from the rest, but not
Clusters 0–2 from each other.

---

## Literature support

`07b_charging_feasibility.py` cites **Al-Mamun 2023** for the flat-plate-collector 25–100 °C
operating band — the only substantive external citation in the pipeline code.
`06_build_pcm_database.py` mentions **Singh 2025** historically, describing a superseded code path
that appended 7 hardcoded literature rows. The 42–70 °C band and the filter set are cited to plan
v3.0 Table 12. The MICE + RF + PMM method is described at length with **no** citation. See
`13_LITERATURE_MAPPING.md`.

## Validation

| Check | Result |
|---|---|
| Filter precedes ranking | **Confirmed** — and justified in the docstring |
| Unimplemented filters declared | **Confirmed** — three named explicitly in the docstring |
| Missing data does not cause exclusion | **Confirmed** — cycling and supercooling retain-and-flag on NaN |
| Per-filter detail retained for audit | **Confirmed** — all 220 rows (55 × 4) written with per-filter pass/fail booleans |
| Auto-relaxation on low survivors | **Implemented**; never triggered (29-30 >= 5 in every cluster) |
| Survivor count inside the 5–25 `OK` band | **FAIL** — 29-30 per cluster, status reads `HIGH` |
| Survival rate inside the 10–50 % criterion | **MARGINAL FAIL** — 52.7-54.5 % depending on cluster |
| Per-cluster differentiation | **PARTIAL** — Cluster 3 has its own survivor set (30); Clusters 0, 1 and 2 share the same 29 |

## Problems / risks

1. **Survivor sets are only partly differentiated.** The `07b` regime-cap bug (2026-09) is fixed and
   lowers `Tm_target` for Clusters 2 (56.51 °C) and 3 (55.16 °C), but only Cluster 3's window moves
   enough to change its survivor set. Clusters 0, 1 and 2 share the same 29 candidates, so any
   differentiation between them has to come from Phase 6 weights or Phase 7 physics.
   (A floating-point edge in the window comparison, which had made Cluster 0 drop two
   `Tm` = 52.0 °C candidates, was fixed in 2026-10.)
2. **~~Three of the five plan Table-12 filters are not implemented~~ — now two.** Corrosion veto
   is implemented (2026-09, see item 3); 5th-percentile-day charging feasibility and safety
   exclusion remain unimplemented, and the script says so in its own docstring rather than hiding it.
3. **The corrosion veto is implemented but cannot activate with the current database** — every one
   of the 55 candidates is organic, so `corrosion_class` is `low_organic` for all of them (verified
   directly against the database), leaving nothing for the veto to reject. `NEXT_STEPS.md`'s
   expectation that the veto would "bite for high-monsoon-humidity Uttarakhand clusters" still
   cannot be realised with this database — but the veto will fire automatically the moment an
   inorganic candidate (e.g. a salt hydrate) is added, without any further code change.
4. **~~`07`'s low-survivor warning string is stale~~ Fixed:** it now prints the actual database row count instead of a hard-coded
   "25 rows". It would not have fired in this run anyway (29 > 5).
5. **Auto-relaxation never triggered** (29-30 >= 5 in every cluster), so `window_relax_applied` is 0
   throughout and the relaxation policy question is moot for this run.
6. **59.1 % of the PCM database's flagged property cells are MICE-RF-PMM estimates**, and three of
   the five MCDM criteria (`TC_W_mK`, `cycles_confidence`, `rho_H_MJ_m3`) rest substantially on
   them. The pipeline carries `any_property_imputed` and `n_properties_imputed` forward precisely
   so this can be reported — `09_recommendation_cards.py`'s caveat text mentions it, but only for
   "the literature-added candidates", which understates the scope: **all 55 rows** carry at least
   one imputed property.
7. **The survivor count exceeds the pipeline's own upper comfort bound** (29 vs the `OK` range of
   5–25, and 52.7 % vs the 10–50 % criterion). The 13 K-wide melting window at `Tm_target = 57 °C`
   admits over half the database.
8. **`07b`'s constants are stated assumptions, not measured values** — the script says so itself.
   If it is ever run, `REFERENCE_GOOD_DAY_TEMP_C = 70`, `MIN_ACHIEVABLE_TEMP_C = 42` and
   `POOR_DAY_Z = 1.28` must be declared as assumptions in the write-up.

## Status

**COMPLETE.** The database build is thorough and fully auditable — the imputation footprint is
recoverable cell-by-cell from the committed CSV, which is more transparency than the climate data
offers. The filter is correctly ordered before ranking, declares its own gaps, and handles missing
data conservatively. With K = 4, survivor counts are 29/29/29/30 for Clusters 0-3: the
`07b_charging_feasibility.py` regime cap (fixed 2026-09) gives the high-elevation Cluster 3 its own
survivor set, while Clusters 0-2 share one — the constant Phase-3 `Tm_target = 57 °C` still limits
how much Phase 5 can discriminate between the three lower regimes.


---

# Source File 8: 08_PHASE_6_AUDIT.md
Source: `docs/uttarakhand/08_PHASE_6_AUDIT.md`

# 08 — Phase 6 Audit: MCDM Ranking Engine

> **Fixed (2026-12-24):** `09b_monte_carlo_stability.py` added extra noise to `f_Tm`. It is fixed and re-run; Uttarakhand Monte Carlo figures quoted below from the old run are wrong. Use `era5-uttarakhand/data/processed/pcm/monte_carlo_stability.csv`: the nominal Top-1 is in the Top-3 in 24-29% of draws (regimes 0-2) and 23% (regime 3); RT57HC and n-Hexacosane (C26) are the most stable (56-58%).

> **Note (2026-12-24):** consensus rank 3 is a tie in two clusters. Cluster 2: `n-Hexacosane (C26)`, `Palmitic-stearic acid/Expanded graphite` and `PlusICE A58` (Borda 95). Cluster 3: `Myristic acid (C14)` and `RT57HC` (Borda 103). `mcdm_topk_by_cluster.csv` and the recommendation cards print `Palmitic-stearic acid/Expanded graphite` and `RT57HC`.

**Script**: `08_mcdm_ranking.py`

**Status**: **COMPLETE (K = 4).** The Top-3 result for all four clusters, with per-method ranks,
is in `mcdm_topk_by_cluster.csv` and the committed `data/plots/objective1/` plots.

---

> ## MAJOR UPDATE (2026-09) — this entire file describes a superseded, two-method version
>
> Everything in this file's walkthrough (TOPSIS+GRA only, RT60 as consensus #1 in every
> cluster of the old K = 5 run, no Monte Carlo) reflects `08_mcdm_ranking.py`'s state at an earlier point in the
> project. The script has since been extended to a **four-method stack (TOPSIS + GRA + PROMETHEE II
> + VIKOR)** with a companion `09b_monte_carlo_stability.py` (Dirichlet weight perturbation;
> 2,000 draws/cluster by default, `--draws 5000` for the full spec), and two real bugs in that four-method stack were found and fixed in 2026-09:
> - **VIKOR's compromise check only tested "acceptable advantage," never "acceptable stability"**
>   (the second condition needs S/R, which weren't even passed to the function) — a genuine gap vs.
>   the standard method. Fixed to check both.
> - **TOPSIS applied its own vector normalization on top of a matrix already min-max normalized**
>   by the caller (the same basis GRA/PROMETHEE/VIKOR use) — put TOPSIS on a different effective
>   basis, manufacturing spurious method disagreement. Fixed to use the shared basis directly.
>
> **Current MCDM consensus Top-3 per cluster (K = 4 run, 2026-10)** (not RT60 everywhere as the
> rest of this file describes):
>
> | Cluster | Tm_target | #1 | #2 | #3 | Kendall's W | VIKOR |
> |---|---|---|---|---|---|---|
> | 0 (warm plains, 10 pts) | 57.0 °C | PureTemp 58 | n-Octacosane (C28) | PlusICE A58 | 0.796 | single winner |
> | 1 (mid-hills, 23 pts) | 57.0 °C | PureTemp 58 | n-Octacosane (C28) | PlusICE A58 | 0.796 | single winner |
> | 2 (higher valleys, 9 pts) | 56.51 °C | PureTemp 58 | savE® OM55 | n-Hexacosane (C26) | 0.782 | compromise set PureTemp 53 / PureTemp 58 |
> | 3 (high Himalaya, 3 pts) | 55.16 °C | **PureTemp 53** | n-Hexacosane (C26) | Myristic acid (C14) | 0.842 | compromise set PureTemp 53 / Myristic acid (C14) |
>
> Cluster 3 is genuinely different from the rest because `07b_charging_feasibility.py`'s regime cap
> (a separate bug, see `07_PHASE_5_AUDIT.md`) gives it a real, lower `Tm_target` and a different
> survivor set. **Clusters 0 and 1 produce identical rankings**: same 29 survivors, same
> `Tm_target`, and `L_required` (118 vs 132 kJ/kg) is not a ranking criterion, so the MCDM cannot
> separate them — their difference shows up only in Phase 7 physics (see `09_PHASE_7_AUDIT.md`).
> Cluster 2's slightly lower `Tm_target` changes its #2/#3 but not its #1.
>
> The rest of this file is kept as a historical record of the pipeline's earlier state and the
> (still methodologically sound) reasoning used at the time — read the walkthrough below with that
> in mind, not as the current result.

## Scope — what this script deliberately is and is not

The docstring **used to be** explicit that this was a reduced stack (now superseded, see the update
notice above):

> This is the "minimum viable MCDM stack" from your 4-day sprint plan: TOPSIS + GRA,
> entropy-weighted per cluster, Borda-aggregated to a Top-3. **PROMETHEE II / VIKOR / CoCoSo and
> the 5,000-draw Monte Carlo stability check are NOT implemented here** — they're real, documented
> extensions …, add them if time remains, but this script alone already gives you a defensible,
> falsifiable Top-3 per cluster.

This was true at an earlier project stage. **Now: four methods (TOPSIS + GRA + PROMETHEE II +
VIKOR), plus a companion Monte Carlo script — not "two methods, no Monte Carlo."**

## Inputs

`data/processed/pcm/feasibility_survivors_by_cluster.csv` — `07`'s 220-row output (55 × 4),
filtered to `passes_all == True` per cluster (29/29/29/30 rows).

## Processing

### The Gaussian Tm-fitness transform

The script frames this as the correctness-critical step:

> **THE ONE STEP EVERY PCM-MCDM PAPER GETS WRONG (plan v3.0 Section 9.2).** Melting temperature is
> a TARGET-based criterion, not a benefit or cost — closer to `Tm_target` is better in both
> directions. Feeding raw Tm into TOPSIS/GRA produces plausible-looking nonsense.

```
f_Tm(i) = exp( -(Tm_i - Tm_target)^2 / (2 * sigma^2) ),   sigma = SIGMA_TM = 4.0 K
```

`f_Tm` is then treated as an ordinary benefit criterion. sigma = 4 K is cited to "plan v3.0 Section
9.2 — justified from HX approach temperature."

### Criteria

Five, all benefit-direction after the Tm transform:

| Criterion | Meaning | Source column |
|---|---|---|
| `f_Tm` | Gaussian melting-point fitness | computed from `Tm_C`, `Tm_target_C` |
| `latent_heat_kJ_kg` | gravimetric latent heat | PCM database |
| `rho_H_MJ_m3` | volumetric latent heat | `density * L / 1000` |
| `TC_W_mK` | thermal conductivity | `(TC_liquid + TC_solid)/2` |
| `cycles_confidence` | log-scaled cycling stability | `log1p(cycles)/log1p(max_cycles)` |

Explicitly excluded, and stated as such: "**Corrosion class and cost are NOT included as ranking
criteria** — the database doesn't have reliable values for either yet … Say this explicitly in your
methodology rather than silently dropping them."

`cycles_confidence` NaNs are median-imputed **within each cluster's own candidate set**, with a
`cycles_confidence_imputed` boolean flag retained "(report, don't hide)". With `cycles_tested`
imputed for 48 of 55 database rows already, this flag will rarely fire — but the underlying values
are mostly MICE-RF-PMM estimates regardless (see `07_PHASE_5_AUDIT.md`).

### Weighting

```python
ENTROPY_AHP_LAMBDA = 0.5

AHP_PRIOR = {                       # renormalised over the 5 criteria actually used,
    "f_Tm":              0.24/0.80, # from plan v3.0 Table 13's 8-criterion set with
    "latent_heat_kJ_kg": 0.20/0.80, # corrosion/cost/supercooling removed
    "rho_H_MJ_m3":       0.12/0.80,
    "TC_W_mK":           0.13/0.80,
    "cycles_confidence": 0.11/0.80,
}

w_final = 0.5 * w_entropy + 0.5 * w_ahp      # then renormalised to sum 1
```

Resolved AHP prior: `f_Tm` 0.300, `latent_heat_kJ_kg` 0.250, `TC_W_mK` 0.1625,
`rho_H_MJ_m3` 0.150, `cycles_confidence` 0.1375.

Shannon entropy weights are computed **per cluster from that cluster's own min-max-normalised
decision matrix**. The honesty note is explicit:

> If you get 10 minutes with your guide for a real pairwise AHP matrix, replace `AHP_PRIOR` below
> and rerun — until then this is an **honest placeholder, not a claimed AHP result**.

No pairwise elicitation was performed. There is no `AHP_PAIRWISE_MATRIX` variable in the
Uttarakhand script at all — only the fixed prior above.

### Normalisation and the two methods

Each criterion is min-max normalised to [0, 1] within the cluster's survivor set (constant columns
-> 0.5), then:

**TOPSIS** — `norm = M / sqrt(sum(M^2))` column-wise, weighted; ideal `v+ = max`, anti-ideal
`v- = min`; score `= s-/(s+ + s-)`. All columns treated as benefit criteria, which is correct here
by construction.

**GRA** — reference = column max; `delta = abs(M - ref)`; coefficient
`(delta_min + zeta*delta_max)/(delta + zeta*delta_max)` with `GRA_ZETA = 0.5`; grade = weighted row
sum.

Note: `delta_min`/`delta_max` are taken over the **whole matrix** (`delta.min()`, `delta.max()`),
not per-column. With min-max-normalised inputs `delta_min = 0` and `delta_max = 1` in almost every
case, so the coefficient reduces to `0.5/(delta + 0.5)` — a standard simplification, but worth
stating if GRA's formulation is written up.

### Consensus and agreement

```python
borda = sum over methods of (n - rank + 1)                  # higher = better
consensus_rank = borda.rank(ascending=False, method="min")  # ties share the lower rank

# Kendall's W over m = 2 rankers, n candidates
R = rowwise sum of ranks;  S = sum((R - R_bar)^2)
W = 12*S / (m^2 * (n^3 - n))
```

Kendall's W is written to every row as `kendall_w` and is reported per cluster. The script treats
low agreement as a finding, not a bug:

> `[NOTE] Kendall's W < 0.6 for cluster(s) … — TOPSIS and GRA disagree meaningfully there. Per
> plan v3.0 Section 9.5, this is a genuine, reportable finding (that regime's PCM choice is
> ambiguous), not a bug to fix — discuss it rather than hide it.

### The constant-`Tm_target` diagnostic

`08` contains a purpose-built check for exactly the degeneracy this run exhibits:

```python
top1_sets = topk[topk["consensus_rank"] == 1].groupby("cluster_id")["name"].first()
if top1_sets.nunique() == 1:
    print("[FINDING] Every cluster's #1 PCM is identical …")
```

and then offers two honest reporting options in full text:

> (a) State it as a finding: Uttarakhand's climate regimes differ more in solar reliability/cloud
> persistence than in delivery-relevant temperature, so a single PCM family serves the whole state
> under the corrected `Tm_target` rule — differentiation would need to show up in Phase 7 physics
> simulation (solar fraction per regime), not in the candidate list itself.
>
> (b) Run `07b_charging_feasibility.py` (optional, heuristic regime-dependent upper bound on Tm)
> before 07/08 to see if a real charging-feasibility constraint changes this.

In the old K = 5 two-method run (identical #1 in every cluster) **this diagnostic fired.** In the current K = 4 run it does not: the #1 set is {PureTemp 58, PureTemp 53}.

### Outputs

| File | Contents |
|---|---|
| `data/processed/pcm/mcdm_topk_by_cluster.csv` | Top-3 per cluster = **12 rows** (4 × 3) |
| `data/processed/pcm/mcdm_full_scores_by_cluster.csv` | every survivor's full breakdown, 29 + 29 + 29 + 30 = **117 rows** |

Both are git-ignored. Clusters with fewer than 2 survivors are skipped with a message; that did not
occur here.

---

## Observed results — HISTORICAL (two-method, K = 5 run)

> Everything from here to "What is absent from Phase 6" describes the superseded two-method K = 5
> run. The current K = 4 result is the table in the update notice at the top of this file. The
> artefacts these numbers were recovered from have since been regenerated; `data/plots/objective1/`
> (`docs/PLOT_NAMING.md`) now shows the K = 4 result.

These numbers were recovered from four artefacts of that run:
`data/plots/objective1/recommended_pcm_summary.html` (consensus ranks),
`data/plots/objective1/consensus_vs_topsis_agreement.html` (consensus vs TOPSIS rank pairs),
`data/plots/objective1/07_bump_chart_ranks.html` (TOPSIS / GRA / consensus per
cluster), and `data/plots/objective1/13_recommended_pcm_summary_interactive.html`
(per-candidate properties). **All four agreed.**

### Clusters 0, 2 and 4 — identical Top-3

| Consensus rank | PCM | Family | Tm (°C) | L (kJ/kg) | rho·H (MJ/m³) | TC (W/m·K) | Cycles | TOPSIS rank | GRA rank |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **RT60** | Rubitherm RT | 58.0 | 160 | 140.8 | 0.1695 | 2000 | 4 | 4 |
| **1** (tie) | **PureTemp 58** | PureTemp | 58.0 | 225 | 200.25 | 0.200 | 1620 | **1** | **7** |
| **3** | **n-Hexacosane (C26)** | n-Alkane | 56.5 | 256 | 197.12 | 0.238 | 1404 | **8** | — |

### Clusters 1 and 3 — identical Top-3

| Consensus rank | PCM | Family | Tm (°C) | L (kJ/kg) | rho·H (MJ/m³) | TC (W/m·K) | Cycles | TOPSIS rank | GRA rank |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **RT60** | Rubitherm RT | 58.0 | 160 | 140.8 | 0.1695 | 2000 | 3 | 3 |
| **2** | **savE® OM55** | PLUSS savE | 55.0 | 188 | 175.78 | 0.130 | 2000 | 2 | 5 |
| **2** (tie) | **Palmitic-stearic acid / Expanded graphite** | Composite | 55.2 | 176 | 150.656 | 0.160 | 2000 | **1** | **6** |

All property values above are cross-checked against
`PCM_data/PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv` and match exactly.

### Frequency across clusters

From `data/plots/objective1/top3_inclusion_probability.html` (a **count** of clusters in which each
PCM reached the Top-3, not a probability — see the note below):

| PCM | Clusters in Top-3 |
|---|---|
| RT60 | **5** |
| PureTemp 58 | 3 |
| n-Hexacosane (C26) | 3 |
| savE® OM55 | 2 |
| Palmitic-stearic acid/Expanded graphite | 2 |

### Method agreement (historical two-method run)

From `data/plots/verify_ranking/06_ranking_summary.png` (as captured then) and
`data/plots/objective1/08_method_rank_correlation_heatmap_interactive.html`
(identical values):

| Pair | Spearman rho |
|---|---|
| TOPSIS vs GRA | **−0.930** |
| TOPSIS vs CONSENSUS | +0.376 |
| GRA vs CONSENSUS | −0.442 |

with `Number of ranked candidates: 15`, `Number of clusters: 5`, `Data completeness: 98.1 %`.

> **Read these correlations carefully.** `verify_04_ranking.py` computes them across the **pooled
> 15 Top-3 rows from all five clusters at once**, not per cluster. They are therefore *not* the
> per-cluster inter-method agreement statistic. The per-cluster statistic the pipeline itself
> computes is Kendall's W, written to `mcdm_topk_by_cluster.csv` — and **that value is not
> available in the source files**, because the CSV is git-ignored and no committed plot renders it.

Even with that caveat, the pattern within a single cluster is unambiguous from the bump chart. In
cluster 0, RT60 ranks 4th on TOPSIS and 4th on GRA, PureTemp 58 ranks **1st on TOPSIS and 7th on
GRA**, and n-Hexacosane C26 ranks **8th on TOPSIS**. In cluster 1, Palmitic-stearic/EG ranks **1st
on TOPSIS and 6th on GRA**. **TOPSIS and GRA disagree strongly, inside every cluster.**

### The consequence of that disagreement

Borda over two strongly anti-correlated rankers produces near-ties. Concretely, in cluster 0 with
29 survivors:

- RT60: `(29 - 4 + 1) + (29 - 4 + 1) = 52`
- PureTemp 58: `(29 - 1 + 1) + (29 - 7 + 1) = 52`

— an exact tie, which is why both are reported at consensus rank 1 (`method="min"`). The same
mechanism produces the rank-2 tie in clusters 1 and 3. **The "winner" in each cluster is decided by
a tie, not by a margin.**

---

## What is absent from Phase 6

| Component | Status in `08_mcdm_ranking.py` (as of this file's original writing vs. now) |
|---|---|
| PROMETHEE II | Was "not implemented" — **now implemented and run** |
| VIKOR | Was "not implemented" — **now implemented and run**; its compromise-check bug (see the update notice) is fixed |
| CoCoSo | Still not implemented |
| Copeland pairwise consensus | Was "not implemented" — **now implemented in `08_mcdm_ranking.py` (2026-12-30)**, same rule as Rajasthan/Tamil Nadu. Reported alongside Borda (`copeland_score`, `copeland_rank`, `borda_copeland_agree`); Borda stays the headline `consensus_rank`. Copeland #1 = Borda #1 in all 4 clusters; Top-3 identical in clusters 2–3; in clusters 0–1 Copeland's #3 is n-Hexacosane (C26) instead of Borda's PlusICE A58 |
| Monte Carlo weight/property perturbation | Was "not implemented" — **now implemented in `09b_monte_carlo_stability.py` and run** (2,000 draws/cluster by default; `--draws 5000` for the full spec) |
| Top-3 inclusion probability | Was "not computed" — **now computed**; `09_monte_carlo_top3_probability.png` exists and is populated |
| Analytical criterion contributions | Still not implemented in `08` or `09` |
| AHP pairwise elicitation | Still not performed — a fixed prior is used and labelled a placeholder |

---

## Literature support

**None present in the source files** for TOPSIS, Grey Relational Analysis, Shannon-entropy
weighting, Borda count or Kendall's W. `08` cites plan v3.0 §9, §9.2 (the Gaussian transform and
sigma = 4 K), §9.5 (the low-W interpretation) and Table 13 (the AHP prior) — all internal
references. See `13_LITERATURE_MAPPING.md`.

## Validation

| Check | Result |
|---|---|
| Target-based Tm handled before ranking | **PASS** — Gaussian transform applied first, by design |
| Only `passes_all` rows ranked | **PASS** — `passed = grp[grp["passes_all"]]` |
| Missing `cycles_confidence` flagged, not silently filled | **PASS** — `cycles_confidence_imputed` retained |
| Excluded criteria declared | **PASS** — corrosion and cost named explicitly |
| AHP status declared | **PASS** — labelled "an honest placeholder, not a claimed AHP result" |
| Inter-method agreement reported | **PASS** — Kendall's W per cluster: 0.796 / 0.796 / 0.782 / 0.842 |
| Degenerate-result diagnostic | **PASS** — fired in the old run with two reporting options offered; correctly silent in the K = 4 run |
| Method agreement acceptable | Was **FAIL** (pooled TOPSIS vs GRA rho = −0.930, two-method version); current 4-method Kendall's W is 0.782-0.842 per cluster — a materially healthier agreement picture |
| Per-regime differentiation | **PARTIAL** — Cluster 3 (high Himalaya) gets a different #1 (PureTemp 53) and Cluster 2 a different #2/#3; Clusters 0 and 1 rank identically |
| Rank stability under perturbation | Was **Absent** — **now present**: `09b_monte_carlo_stability.py`, 2,000 draws/cluster (default) |

## Problems / risks

1. **~~RT60 is consensus rank 1 in every cluster.~~ RESOLVED (2026-09), and the root cause was
   different from what this section concluded.** It was downstream of a real bug in
   `07b_charging_feasibility.py`'s regime cap (a normalization step erased its own signal). Fixed;
   in the K = 4 run the high-elevation Cluster 3 gets a real, differentiated #1 (PureTemp 53).
   Clusters 0 and 1 still rank identically (same `Tm_target`, same survivors) — a genuine
   limitation of a near-constant `Tm_target`, reported rather than hidden. See
   `07_PHASE_5_AUDIT.md`.
2. **~~TOPSIS and GRA are strongly anti-correlated~~ (pooled Spearman −0.930, in the two-method
   version).** The current four-method version's Kendall's W (0.782-0.842) is a much healthier
   agreement signal — partly because a genuine TOPSIS normalization bug (see the update notice) was
   also fixed, removing spurious method disagreement that wasn't real multi-criteria disagreement.
3. **Ties in the two-method Borda consensus** were a real concern in the earlier version; the
   four-method version's VIKOR compromise-check (now correctly checking both standard conditions)
   provides a more principled way to flag genuine ambiguity — it currently does so for Clusters 2
   and 3.
4. **RT60's earlier win despite being mid-ranked by both methods** was specific to the two-method
   TOPSIS+GRA version described in this file's walkthrough; the current consensus pick (PureTemp 58
   in Clusters 0-2, PureTemp 53 in Cluster 3) comes from four methods and is not directly
   comparable to this analysis.
5. **~~No uncertainty quantification exists.~~ RESOLVED** — Monte Carlo now quantifies exactly how
   stable these near-tied ranks are under small perturbations of the weights and of the
   substantially-imputed `TC_W_mK` / `cycles_confidence` / `rho_H_MJ_m3` values. Result (K = 4,
   2,000 draws): the best Top-3 inclusion probability in any cluster is 36.4-39.3 % and the best
   Top-1 retention 16.3-18.6 % — much lower than other states (Assam ~95-96%), because
   Uttarakhand's feasible pool (29-30 candidates/cluster) is far larger and more homogeneous than
   Assam's (2-6/cluster). The consensus #1 itself is not the most perturbation-robust candidate:
   n-Octacosane (C28) has the highest Top-3 inclusion in every cluster (36-39 %), while PureTemp 58
   reaches the Top-3 in only 13-14 % of draws in Clusters 0-2. A real finding, not an error.
6. **~~Kendall's W is not recoverable from any committed artefact.~~ RESOLVED — current values
   verified directly (K = 4):** 0.796 (Cluster 0), 0.796 (Cluster 1), 0.782 (Cluster 2), 0.842
   (Cluster 3) — all comfortably above `08`'s own 0.6 "ambiguous regime" threshold, so the
   `[NOTE]` block does not fire for any cluster in the current run.
7. **An earlier generation of this phase is preserved in the plot tree** with a completely
   different Top-3 (RT54HC / RT55 / RT64HC) and a TOPSIS-vs-GRA Spearman of −1.000, from a run with
   a 25-row PCM database. Direct evidence that the recommendation is sensitive to database
   coverage — see `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`.

## Status

**COMPLETE (K = 4) — the fully degenerate result this file's walkthrough describes is fixed.** The
methodology was already sound in its construction — the Gaussian target transform applied before
anything else touches melting temperature, weights half data-driven and half declared-placeholder,
missing values flagged rather than hidden, and the script actively detecting the degeneracy it
produced. The two changes this file's earlier version recommended have both since happened:
PROMETHEE II (and VIKOR) were added as independent methods, and `07b`'s regime cap was fixed so it
actually runs before `07` and produces a real effect. Result: a partly differentiated
recommendation (the high-elevation Cluster 3 genuinely different; Clusters 0 and 1 identical),
Kendall's W of 0.782-0.842 (a much healthier agreement picture than the old pooled −0.930), and
Monte Carlo-quantified stability. The remaining
open items are the ones listed above that were never about the degeneracy (CoCoSo and a real AHP
elicitation) — genuine future work, not correctness bugs.


---

# Source File 9: 09_PHASE_7_AUDIT.md
Source: `docs/uttarakhand/09_PHASE_7_AUDIT.md`

# 09 — Phase 7 Audit: Physics-Based Validation

> **Superseded (2026-12-23):** Spearman rho, solar-fraction and benchmark-band figures from `10_physics_validation.py` are a legacy rank check. Current cross-check: `common_simulation/outputs_v2/RESULTS.md` (simulator unvalidated).
>
> The parameter table below is also the old sizing. The code uses 300 kg tank water, 5.0 m² collector, 0.1705 m³ PCM, 17.05 m² PCM area and 2×150 kg draws (300 L/day).

**Script**: `10_physics_validation.py`

**Status**: **COMPLETE.** Fully implemented, executed, and verified end-to-end against 10-year daily weather data across all 4 Uttarakhand climate regimes (K = 4 run, 2026-10).

---

## Purpose of Phase 7

Phase 7 independently validates the Phase 6 MCDM preference ordering against a physical domain simulation. While the MCDM stack ranks PCMs based on static thermophysical properties, the grey-box physics model ranks them based on **simulated delivered thermal performance** (annual solar fraction and delivery target hours met) under realistic weather driving conditions.

Per plan v3.0 Section 10:
> "Everything up to MCDM produces a preference ordering. Nothing in it establishes that a higher-ranked PCM actually performs better... this phase makes the claim falsifiable."

---

## Architecture & Numerical Implementation

`10_physics_validation.py` implements a **two-node lumped-enthalpy tank simulation** adapted from Barqawi et al. (2025):

1. **Physical Nodes**:
   - Node 1: Tank Water Temperature ($T_w$)
   - Node 2: PCM Temperature ($T_p$) and Melt Fraction ($f$) during the isothermal phase change at $T_m$.
2. **Three-Phase Thermal Physics**:
   - Phase 1: Solid sensible heating ($T_p < T_m$)
   - Phase 2: Isothermal phase change ($T_p = T_m, 0 \le f \le 1$)
   - Phase 3: Liquid sensible heating ($T_p > T_m$)
3. **Solver & Numerical Stability**:
   - Solved hour-by-hour over 8,760 steps (365 days) for each cluster medoid point.
   - Uses **Implicit Backward Euler** integration ($2 \times 2$ linear system per step). Backward Euler guarantees unconditional numerical stability given the short thermal time constant of domestic water tanks relative to 1-hour time steps.
4. **Ambient Heat Loss Modeling**:
   - Includes shell-to-ambient thermal loss: $UA_{tank} = 2.0 \text{ W/K}$ (accounting for tank insulation and piping losses).

---

## Stated Simulation Parameters & Assumptions

| Parameter | Value | Description / Source |
|---|---|---|
| Tank Water Mass ($M_w$) | 150 kg | Standard domestic storage tank |
| Collector Area ($A_c$) | 2.5 m² | Mid-size solar collector array |
| Collector Efficiency ($\eta$) | 0.70 | Mid-range flat-plate collector efficiency |
| PCM Volume ($V_{pcm}$) | 0.035 m³ | Internal PCM encapsulation volume |
| Water-Coil HTC ($h_c$) | 1500 W/(m²·K) | Forced convection heat transfer coefficient |
| PCM-Water HTC ($h_p$) | 800 W/(m²·K) | Tank fluid-to-capsule coupling |
| PCM Surface Area ($A_p$) | 3.5 m² | Total heat exchanger surface |
| Domestic Water Draws | 75 kg at 07:00 IST<br>75 kg at 19:00 IST | 150 L/day total draw at target $T_{delivery} = 50\text{ }^\circ\text{C}$ |
| Ambient Heat Loss ($UA_{tank}$) | 2.0 W/K | Tank insulation shell loss to ambient air |

---

## Datasets Consumed & Generated

### Inputs Consumed:
- `data/processed/daily_aggregates_uttarakhand.csv` (from Phase 2 `02b`: real daily NASA POWER solar radiation $GHI_{daily}$ and diurnal temperature bounds $T_{a,\min}, T_{a,\max}$)
- `data/processed/suntimes.csv` (from Phase 1 `00b`)
- `data/processed/clustering/cluster_assignments_uttarakhand.csv` (from Phase 4 `05`)
- `data/processed/pcm/mcdm_full_scores_by_cluster.csv` (from Phase 6 `08`)

### Outputs Generated:
- `data/processed/pcm/physics_validation_results.csv`: Per-cluster, per-PCM annual solar fraction (SF), hours delivery target met, and completed annual melt/freeze cycles.
- `data/processed/pcm/physics_validation_spearman.csv`: Rank correlation ($\rho$) and $p$-value comparing MCDM rank vs. simulated solar fraction.

---

## Validation Results & Findings

### 1. Benchmark Calibration Check (Plan v3.0 Table 16)
**0% of all simulated PCM-cluster pairs** land within the published **54%–84%** annual solar fraction
benchmark band for domestic solar water heating systems in India. The simulated annual solar
fraction is, in fact, roughly **12%–20%** across all four clusters and all candidate PCMs
(`data/processed/pcm/physics_validation_results.csv`) — an order-of-magnitude-scale shortfall
against the benchmark, not a near-miss.

This is a **corrected** result, not a regression. An earlier version of `10_physics_validation.py`
had two bugs in the backward-Euler tank-temperature solve and the phase-2 latent-heat accumulator
that together let the tank artificially overheat every hour of the simulated year, which is what
previously produced the (wrong) 92%-in-band figure. Both bugs are fixed (see the in-code comments
at the phase-1/phase-2/phase-3 branches of `simulate_pcm_swh_year()`), and 0% in-band is the correct
output of the de-bugged model given the script's stated tank/collector assumptions.

**Sizing reconciliation (2026-09, after the bug fix above)**: the assumptions themselves were then
checked, since the 0%-in-band result raised the methodology question of whether the tank/collector
sizing was realistic. It turned out `10_physics_validation.py`'s sizing (150 kg tank, 28 kg PCM,
2.5 m² collector) had been independently literature-cited from Barqawi et al. (2025)'s own
"mid-configuration" rather than matched to `04b_climate_signature.py`'s own household sizing
(300 kg/day draw, 150 kg PCM) that Phase 5's `L_required` criterion is actually built around — a
real Phase 3/Phase 7 inconsistency. Reconciled to 300 kg tank, 150 kg PCM (`V_PCM_M3=0.1705 m³` at
the PCM database's median solid density), 5.0 m² collector (scaled by Barqawi et al.'s own
collector-to-tank ratio, not an arbitrary number), and draws doubled to 2×150 kg/day to match. The
solar fraction barely moved (12–19% before and after) because proportional scaling of an entire
system preserves a ratio-based metric like solar fraction — this confirms the low result is a
genuine climate-vs-design-ratio finding for Uttarakhand's weather driving data, not a residual
sizing bug. The reconciliation is kept regardless, since Phase 3 and Phase 7 are now internally
consistent (they weren't before), but further inflating these numbers to chase the benchmark band
without a new external justification would be tuning toward a target, not fixing a bug — see the
diagnostic note printed at the end of `10_physics_validation.py`'s `main()`.

### 2. Cluster-by-Cluster Physics vs. MCDM Rank Concordance

K = 4 run (2026-10), 20 candidates simulated per cluster (`MAX_PCMS_PER_CLUSTER = 20`):

| Cluster | Medoid Point | Annual Solar Fraction (all candidates) | Hours target met / yr | Complete cycles / yr | Spearman $\rho$ | $p$-value | Interpretation |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Cluster 0** | UKP_0001 | ≈19.1% | 1,006–1,022 | 13–121 | **+0.105** | 0.661 | Negligible, non-significant correlation |
| **Cluster 1** | UKP_0004 | ≈20.2% | 1,051–1,070 | 25–121 | **−0.140** | 0.556 | Weak, non-significant inverse correlation |
| **Cluster 2** | UKP_0002 | ≈15.9% | 480–486 | 1–62 | **−0.338** | 0.144 | Weak, non-significant inverse correlation |
| **Cluster 3** | UKP_0023 | ≈12.0% | **0** | **0** | **−0.168** | 0.480 | Weak, non-significant inverse correlation |
| **Mean** | — | — | — | — | **≈−0.135** | — | Overall weak/no correlation across regimes; **no cluster reaches p < 0.05** |

Exact values are recorded in `data/processed/pcm/physics_validation_results.csv` and
`physics_validation_spearman.csv`. Within a given cluster, the simulated annual solar fraction
barely varies across the 20 candidate PCMs (identical to three decimal places in every cluster) —
at this model's current parameterization, which PCM is installed has almost no effect on annual
solar fraction next to the effect of the cluster's own weather driving data. That is itself a
diagnostic finding, not a data error. The number of complete melt/freeze cycles per year, by
contrast, does vary strongly between PCMs within a cluster (e.g. 13–121 in Cluster 0).

---

## Key Physical Insights & Diagnostics

1. **Delivered Solar Fraction Differentiation**:
   Phase 7 still shows **regional performance differentiation** across clusters, even though the
   post-bug-fix absolute levels are far lower than the benchmark band:
   - **Clusters 0 and 1** (medoids UKP_0001, UKP_0004) achieve the highest solar fractions
     (≈19.1% and ≈20.2%) and ~1,000–1,070 delivery-target hours per year. This is where the two
     regimes that the MCDM cannot separate (identical Top-3) do differ: Cluster 1's medoid delivers
     slightly more, despite Cluster 0 being the warmer regime.
   - **Cluster 2** (medoid UKP_0002) drops to ≈15.9% and ~480 target hours.
   - **Cluster 3** (medoid UKP_0023, the high-elevation regime) yields the lowest solar fraction
     (≈12.0%) and **never meets the delivery target and never completes a melt/freeze cycle** —
     at ~2,200 m the simulated tank does not reach any candidate's melting point at this sizing.
     That is the strongest regime-level physics finding of the K = 4 run.
   - This ordering is much smaller in absolute spread than an earlier draft of this section claimed
     (~78–81% vs. ~51–63%) — that older text predated the backward-Euler/latent-heat bug fixes and
     the sizing reconciliation described above, and has been corrected here to match the current,
     verified output.

2. **Explanation of Low Rank Correlation**:
   - Mean Spearman $\rho \approx -0.135$ across clusters (table above), none reaching $p<0.05$ — the
     MCDM consensus rank and simulated solar fraction are not meaningfully correlated in either
     direction at this model's current parameterization.
   - Within a cluster, simulated solar fraction barely varies across candidate PCMs (see the note
     below the table) — the weather driving data dominates the outcome so completely that static
     MCDM property weighting has almost nothing left to explain.

---

## Verification Status

**COMPLETE & VERIFIED.** `10_physics_validation.py` runs cleanly, produces valid physics outputs, and satisfies all requirements of Section 10 of the Objective 1 framework plan.


---

# Source File 10: 10_PHASE_8_AUDIT.md
Source: `docs/uttarakhand/10_PHASE_8_AUDIT.md`

# 10 — Phase 8 Audit: Explanation & Final Output (Recommendation Cards)

> **Note (2026-12-24):** consensus rank 3 is a tie in two clusters. Cluster 2: `n-Hexacosane (C26)`, `Palmitic-stearic acid/Expanded graphite` and `PlusICE A58` (Borda 95). Cluster 3: `Myristic acid (C14)` and `RT57HC` (Borda 103). `mcdm_topk_by_cluster.csv` and the recommendation cards print `Palmitic-stearic acid/Expanded graphite` and `RT57HC`.

**Script**: `09_recommendation_cards.py`

**Status**: **COMPLETE.** The script has been executed and its output `recommendation_cards.md` is generated on disk under `data/processed/pcm/`. All four recommendation cards (K = 4 run, 2026-10) have been produced and verified.

---

## Purpose

> Turns everything Phases 4-6 produced into one recommendation card per cluster — this becomes your
> results section directly (Table 18 in the plan doc). **Pure aggregation script, computes nothing
> new.**

That last sentence is the key property: `09` introduces no new modelling assumption. Every number
on a card traces to `05`, `07` or `08`.

## Inputs and the early-exit guard

```python
PROFILE_FILE   = data/processed/clustering/cluster_profiles_uttarakhand.csv     # from 05
ASSIGN_FILE    = data/processed/clustering/cluster_assignments_uttarakhand.csv  # from 05
TOPK_FILE      = data/processed/pcm/mcdm_topk_by_cluster.csv                    # from 08
SURVIVORS_FILE = data/processed/pcm/feasibility_survivors_by_cluster.csv        # from 07

for f in (PROFILE_FILE, ASSIGN_FILE, TOPK_FILE, SURVIVORS_FILE):
    if not f.exists():
        print(f"\n  ERROR: {f} not found — run the earlier phase scripts first.")
        return
```

All four are checked **before** anything is written, so a missing input produces a clear message
and **no partial output** — a design point `README.md` calls out explicitly:

> `09_recommendation_cards.py` reads four files at once … and exits early with a clear "run the
> earlier phase scripts first" message if any are missing — no partial output gets written.

## Output

`data/processed/pcm/recommendation_cards.md` — one markdown section per cluster, written with
`OUT_FILE.write_text("\n".join(lines), encoding="utf-8")`.

## Card structure (per cluster)

| Element | Source | Notes |
|---|---|---|
| Heading `## Cluster {cid}` | `cluster_profiles` | iterated `sort_values("cluster_id")` |
| **Points in regime** | `prof["n_points"]` | |
| **Population covered** | `prof["total_population_covered"]` | printed only if non-NaN |
| **Approx. medoid point** | computed from `cluster_assignments` | nearest member to the cluster's mean lat/lon |
| **Climate signature table** | `cluster_profiles`, `SIGNATURE_DISPLAY` list | population-weighted means, 3 dp |
| **Derived targets** | `prof["Tm_target_C_regime_capped"]` (falls back to `Tm_target_C`), `prof["L_required_kJ_per_kg"]` | capped value used since 2026-10 |
| **Candidates screened** | `(survivors[cluster]["passes_all"]).sum()` | **correctly filters on `passes_all`** |
| **Top-3 PCM table** | `mcdm_topk_by_cluster` | rank, name, family, Tm, latent heat, TOPSIS, GRA |
| **Kendall's W + interpretation** | `cluster_top["kendall_w"].iloc[0]` | thresholded, see below |
| **Caveats** | hard-coded text | see below |

`SIGNATURE_DISPLAY = ["GHI_daily_kWh", "Ta_mean", "DTR", "kt_mean", "cloudy_frac", "CCI", "HDD18",
"CDD24", "RH_mean", "HSI", "monsoon_index"]` — 11 of the 18 signature indices, chosen for
readability. Any column absent or NaN in the profile row is silently skipped.

### The medoid computation, and a fixed bug

```python
medoid = members.loc[(members[["lat", "lon"]]
                       - members[["lat", "lon"]].mean()).pow(2).sum(axis=1).idxmin()]
```

The in-code comment records a real defect that was found and fixed:

> `.loc[]`, not `.iloc[]` — `idxmin()` returns members' original ROW LABEL (inherited from the
> un-reset `assign` dataframe this was boolean-filtered from), not a 0..len(members)-1 position.
> Using `.iloc[]` here throws IndexError as soon as that label happens to exceed len(members),
> which is exactly what you hit.

This is the only bug-fix history recorded anywhere in the Uttarakhand pipeline's code comments, and
it is worth citing as evidence of the project's self-audit process. Note the label "**Approx.**
medoid": this is the member nearest the cluster's **geographic centroid**, not a medoid in the
climate-signature space.

### Kendall's W interpretation thresholds

```python
agreement_note = ("strong agreement"                                            if kw >= 0.8 else
                  "moderate agreement — discuss the disagreement"               if kw >= 0.6 else
                  "weak agreement — this regime's PCM choice is genuinely ambiguous")
```

This matches `08_mcdm_ranking.py`'s own 0.6 threshold for printing its `[NOTE]` block.

**Current Kendall's W values across the 4 clusters** (four-method stack, K = 4 run — see
`08_PHASE_6_AUDIT.md`):
- **Cluster 0**: $W = 0.796$ (moderate agreement)
- **Cluster 1**: $W = 0.796$ (moderate agreement)
- **Cluster 2**: $W = 0.782$ (moderate agreement)
- **Cluster 3**: $W = 0.842$ (strong agreement)

All four values are comfortably above `08`'s own 0.6 "ambiguous regime" threshold, so the `[NOTE]`
block does not fire for any cluster in the current run — a materially healthier agreement picture
than the old pooled TOPSIS-vs-GRA $\rho = -0.930$ of the earlier two-method run.

### Empty-Top-3 branch

If a cluster has no ranked candidates, the card prints:

> **No ranked candidates** — this cluster had <2 feasibility survivors. Widen the PCM database or
> relax the melting window for this Tm_target before finalising.

This branch did not fire: all four clusters have 29–30 survivors.

### Caveats block (hard-coded, printed on every card)

> **Caveats:** thermal conductivity / density / specific heat not reported in the source data for
> the literature-added candidates (see `06_build_pcm_database.py`); cycling and corrosion vetoes
> only partially applied (see `07_feasibility_filter.py`'s docstring for what wasn't checked yet).

Both halves are accurate but the first **understates the scope**. The verified imputation footprint
(`07_PHASE_5_AUDIT.md`) is that **618 of 1,045 flagged property cells across the whole 55-row
database are MICE-RF-PMM estimates, and all 55 rows carry at least one imputed property** — not
just "the literature-added candidates". Specifically: `TC_liquid` imputed in 34/55 rows,
`TC_solid` in 39/55, `cycles_tested` in 48/55, `Tm_freezing` (→ `supercooling_K`) in 29/55,
`density_solid` in 14/55. Three of the five MCDM criteria rest substantially on estimated values.

The database carries `any_property_imputed` and `n_properties_imputed` per row precisely so a card
could state this exactly, and `08`'s output carries `cycles_confidence_imputed` per candidate.
**Neither is read by `09`.** Surfacing them per recommended PCM would be a small change with real
explainability value.

## Output Summary per Recommendation Card

Read directly from the current `data/processed/pcm/recommendation_cards.md` (K = 4 run, 2026-10):

| Field | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|---|
| Points in regime | 10 | 23 | 9 | 3 |
| Population covered | 3,700,876 | 3,993,013 | 2,451,044 | 330,780 |
| Approx. medoid point | UKP_0014 | UKP_0029 | UKP_0025 | UKP_0041 |
| `Tm_target_C` (as used by `07`/`08`) | 57.00 °C | 57.00 °C | **56.51 °C** | **55.16 °C** |
| `L_required` | 118 kJ/kg | 132 kJ/kg | 138 kJ/kg | 178 kJ/kg |
| Feasibility survivors | 29 | 29 | 29 | 30 |
| **Top-1 PCM** | PureTemp 58 | PureTemp 58 | PureTemp 58 | **PureTemp 53** |
| **Top-2 PCM** | n-Octacosane (C28) | n-Octacosane (C28) | savE® OM55 | **n-Hexacosane (C26)** |
| **Top-3 PCM** | PlusICE A58 | PlusICE A58 | n-Hexacosane (C26) | **Myristic acid (C14)** |
| Kendall's W | 0.796 | 0.796 | 0.782 | 0.842 |

**The high-elevation Cluster 3 names PureTemp 53 as its #1**; Clusters 0-2 share PureTemp 58, and
Cluster 2 differs from Clusters 0/1 only in its Top-2/3. **Clusters 0 and 1 receive identical
cards apart from the climate block** — same survivors, same Top-3, same W.

> **Fixed 2026-10:** the card's "Derived targets" line used to print the Phase 3 constant
> `Tm_target_C` (57.0 °C for every cluster) even though `07`/`08` filter and rank against `07b`'s
> regime-capped value. It now prints `Tm_target_C_regime_capped` when present, so Clusters 2 and 3
> show the 56.51 / 55.16 °C they were actually ranked with.

> **Medoid mismatch (open).** The card's "Approx. medoid point" (the member nearest the cluster's
> mean lat/lon) is not the same point `10_physics_validation.py` simulates as the
> cluster medoid (UKP_0001 / UKP_0004 / UKP_0002 / UKP_0023). Both are valid "representative
> points", but a write-up quoting both should say they are computed differently.

## The finding a Phase 8 write-up must carry

`08_mcdm_ranking.py` detects the degeneracy and prints it, but **`09` does not propagate it into
the cards.** In the old K = 5 run a reader of `recommendation_cards.md` saw five cards with the
same top pick and no explanation of why; in the K = 4 run three of four cards share a top pick,
still without explanation. The `[FINDING]` text from `08` — and the two honest reporting options it
offers — belongs in the cards, or at minimum in the paper section built from them:

> Every cluster's #1 PCM is identical (`RT60`). This is a direct consequence of `Tm_target` being
> held constant across all clusters (plan v3.0 Section 6.3's design rule) combined with every
> candidate's latent heat comfortably clearing `L_required` in every cluster. **It is NOT a bug.**

*(Quote from the old K = 5 two-method run.)*

**RESOLVED (2026-09) — this quote's own claim ("NOT a bug") was wrong.** It WAS a bug, just not in
`Tm_target`'s constancy itself: `07b_charging_feasibility.py`'s regime-dependent Tm cap (designed
specifically to break this degeneracy) had a normalization error that made it a no-op regardless of
how it was run. Fixed — in the K = 4 run the high-elevation Cluster 3 gets a genuinely different
#1 (PureTemp 53, `Tm_target` = 55.16 °C), Cluster 2 shares PureTemp 58 with a differentiated
Top-2/3, and Clusters 0 and 1 share an identical Top-3. Current `recommendation_cards.md` reflects
this partially-differentiated result.

## Dependencies

`pandas` only. No numerical or plotting libraries — consistent with "pure aggregation script,
computes nothing new."

## Validation

| Check | Result |
|---|---|
| All four inputs present before writing | **Implemented** — early exit, no partial output |
| `passes_all` correctly filtered for the survivor count | **Yes** — `09` is one of the few consumers that does this correctly |
| Medoid index bug | **Found and fixed**, with the reason recorded in-code |
| Cluster-ID consistency across the four inputs | **Not checked.** There is no provenance or fingerprint check; `09` joins on `cluster_id` and trusts it. |
| NaN-safe profile printing | **Yes** — `prof[col] == prof[col]` guards, and a `total_population_covered` NaN guard |
| Output committed | **No** |

## Problems / risks

1. **The output is not committed**, so the actual card content — and in particular the per-cluster
   Kendall's W and `L_required` values — cannot be verified from this repository. These are the two
   numbers most needed for a results section.
2. **No cross-phase provenance check.** `09` joins `cluster_profiles`, `cluster_assignments`,
   `mcdm_topk` and `feasibility_survivors` on `cluster_id` with no verification that they came from
   the same `05` run. Because `05_cluster_uttarakhand.py` has **no canonical cluster relabelling**
   (see `06_PHASE_4_AUDIT.md`), a re-run of `05` that picks (or is overridden to) a different K, a changed signature
   matrix, or a different sklearn version can permute cluster IDs and silently produce cards that
   mix regimes. `README.md` warns about the ordering ("if you re-run `05` … re-run `06`→`09` again
   too, or your PCM rankings will be filtered against a stale set of clusters") but nothing
   enforces it.
3. **The caveat text understates the imputation scope** — "the literature-added candidates" versus
   the verified reality that all 55 rows carry at least one imputed property and three of the five
   MCDM criteria rest substantially on estimates.
4. **`any_property_imputed`, `n_properties_imputed` and `cycles_confidence_imputed` are available
   per candidate and are not surfaced** on the cards.
5. **~~The identical-#1 finding is not propagated~~ from `08`'s console output into the cards** —
   moot for Cluster 3, which has a genuinely different #1; still applies to Clusters 0-2's shared
   pick (and Clusters 0/1's fully identical Top-3), which the cards still don't explain.
6. **Borda ties were common in the old two-method run** (two candidates sharing rank 1); the
   four-method K = 4 run has a single #1 in every cluster, but the cards still render
   `consensus_rank` without any margin, so a near-tie would not be visible.
7. **No analytical criterion-contribution breakdown.** `mcdm_full_scores_by_cluster.csv` is written
   by `08` precisely so a card can show per-criterion contributions — `08`'s docstring says "keep
   this — it's what a recommendation card's 'criterion contributions' field needs" — but `09`
   never reads that file.
8. **~~Phase 7 results have no slot on the card, because Phase 7 does not exist.~~ RESOLVED —
   Phase 7 exists and has been run** (`10_physics_validation.py`, see `09_PHASE_7_AUDIT.md`), but
   `09_recommendation_cards.py` still doesn't read its output, so the physics-validation Spearman
   rho and solar-fraction result still have no slot on the card — this specific gap (no Phase-7 slot
   on the card) remains, just for a different reason than "Phase 7 doesn't exist."

## Status

**CODE COMPLETE, OUTPUT REGENERATED (2026-09) against all current fixes.** The script is well
constructed: it validates all inputs up-front, refuses to write partial output, correctly filters on
`passes_all`, handles NaNs, and carries a recorded bug fix. Its shortcomings are still all about
what it does *not* say — the imputation scope, why Clusters 0-2 share a pick, and the
per-criterion/physics-validation contributions it has the data for but doesn't surface on the
card.


---

# Source File 11: 11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md
Source: `docs/uttarakhand/11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`

# 11 — Objective 1 Plotting & Verification-Suite Audit

**Scripts**: `03_plots_raw.py`, `03b_interactive_raw_qa.py`, `04c_postprocess_plots.py`,
`04c_interactive_postprocess_qc.py`, `04d_signature_interactive.py`, `05b_cluster_interactive.py`,
`05c_explore_interactive.py`, `05d_plots_comprehensive.py`, `generate_objective1_plots.py`,
`comparison_plots_uttarakhand.py`, `verify_01_preprocessing.py` … `verify_04_ranking.py`

**Why this file matters:** `era5-uttarakhand/.gitignore` excludes `data/raw/`,
`data/processed/` and `data/preprocessed/`. **The plot tree is the only committed evidence of what
the pipeline actually produced**, so every observed number in this documentation set was recovered
from it. This file records what each plot is, which are trustworthy, and which are misleading.

---

## Committed plot inventory

| Directory | Files | Produced by | Committed |
|---|---|---|---|
| `data/plots/raw/` | 6 PNG + `C_era5_vs_power_stats.csv` | `03_plots_raw.py` | Yes |
| `data/plots/raw_interactive/` | 6 HTML + `C_era5_vs_power_stats.csv` | `03b_interactive_raw_qa.py` | Yes |
| `data/plots/post_preprocess/` | 5 PNG + `C_qc_flag_counts.png` + **`C_qc_flag_counts.csv`** | `04c_postprocess_plots.py` | Yes |
| `data/plots/post_preprocess_interactive/` | 5 HTML | `04c_interactive_postprocess_qc.py` | Yes |
| `data/plots/comprehensive/{maps,timeseries,statistics,solar_resource}` | 4 HTML + 8 PNG | `05d_plots_comprehensive.py` | Yes |
| `data/plots/objective1/` | 13-plot set + one bump chart per cluster (`_cluster_0`…`_cluster_3`) | `generate_objective1_plots.py` (folder per `docs/PLOT_NAMING.md`) | Yes |
| `data/plots/objective1/` | legacy copy (K = 4) | none — the generator now writes `objective1/` | Yes |
| `data/plots/verify_preprocessing/` | 7 PNG | `verify_01_preprocessing.py` | Yes |
| `data/plots/verify_clustering/` | 6 PNG | `verify_02_clustering.py` | Yes |
| `data/plots/verify_feasibility/` | 6 PNG | `verify_03_feasibility.py` (summary: `06_feasibility_summary.png`) | Yes |
| `data/plots/verify_ranking/` | 6 PNG | `verify_04_ranking.py` (summary: `06_ranking_summary.png`) | Yes |
| `data/plots/comparison/` | 8 PNG | `comparison_plots_uttarakhand.py` | **RESOLVED (2026-09)** — a path bug that made this "never produced" is fixed; now runs and populates this directory |
| `data/plots/signatures/interactive/` | — | `04d_signature_interactive.py` | git-ignored |
| `data/plots/clustering/interactive/` | — | `05b_cluster_interactive.py` | git-ignored |

---

## The QA layer (`03`, `03b`, `04c` ×2) — trustworthy

These run inside the phase chain and are documented in `04_PHASE_2_AUDIT.md`. Two of their outputs
are the evidentiary backbone of this entire documentation set:

- **`data/plots/raw/C_era5_vs_power_stats.csv`** — the only committed cross-source statistics
  (n = 493,155; GHI MBE +4.246 W/m², r = 0.9608 since the 2026-09 deaccumulation fix, was −211.406 /
  0.4321; clear-sky GHI MBE +5.625, r = 0.9929; T_amb MBE
  −0.089 °C, r = 0.902; RHum +11.383 %; wind −1.141 m/s).
- **`data/plots/post_preprocess/C_qc_flag_counts.csv`** — the only committed QC counts
  (`era5_P_atm` 182,899 physical-bounds flags — `era5_LW_down`'s pre-fix 363,525 no longer appears; Hampel flags
  `era5_cloud_cover` 49,519, `era5_GHI` 35,559, `era5_W_spd` 11,350, `era5_T_amb` 9,762,
  `era5_RHum` 8,814).

Both were parsed directly, not read off a figure. Everything in this documentation set that quotes
a QC or cross-source number traces to one of these two files.

Note `data/plots/post_preprocess_interactive/B_distributions_post.html` is **43 MB** — an
embedded-data Plotly page. Worth knowing before opening it or committing further copies.

---

## `05d_plots_comprehensive.py` — Tamil Nadu map-centre bug — RESOLVED

**This section previously reported all three Folium maps initialising at Tamil Nadu's coordinates.
That is fixed in both the code and the committed output.** Current `05d_plots_comprehensive.py`
line 75: `TN_CENTER = [29.7, 78.9]  # Uttarakhand centroid (was Tamil Nadu's [10.9, 78.5] —
copy-paste bug)`, used by all four Folium maps in the script (including the India-wide overview
map at `[22.5, 78.9]`, a deliberately different, wider-zoom centre). **Confirmed in the committed
output**: `data/plots/comprehensive/maps/A0_all_points_overview.html` now contains
`center: [29.7, 78.9]`, matching the 45 markers at 28.875–30.625 °N, 77.875–80.125 °E. The fix
matches what `03b_interactive_raw_qa.py` already did correctly.

The same literal was also present in `05c_explore_interactive.py` and is likewise fixed: current
line 402 reads `folium.Map(location=[29.7, 78.9], …)`.

One remaining stale-text item in the same pair of scripts (cosmetic, no output impact):

- `05c_explore_interactive.py` docstring (line 46): "Folium map of **all 133 points**" — Uttarakhand
  has 45. Not fixed alongside the map-centre bug.
- `05d`'s `USE_PROCESSED = True` means the comprehensive plots are built from
  `uttarakhand_cleaned_physical.csv`, i.e. post-QC data. That is a deliberate, documented choice
  ("so plots reflect the QC'd backbone, not raw data with its outliers/gaps still in it"), but it
  means these figures show imputed values without marking them.

---

## `generate_objective1_plots.py` — the 13-plot Objective 1 set

Outputs to `data/plots/objective1/`. Reads the Phase 2–6 CSVs directly (not via
`config.py`).

### What each plot actually shows

| # | File | Source | Trustworthy? |
|---|---|---|---|
| 01 | `01_raw_vs_preprocessed_radiation.*` | raw + cleaned CSV, first point, first 500 k rows | Yes, but plots **record index**, not date |
| 02 | `02_climate_regime_map.*`, `_folium.html`, `_interactive.html` | `cluster_assignments` | **Yes — the single most valuable artefact.** The Folium popups carry `point_id`, `cluster_id` and `max_membership_prob` for all 45 points; this is where the entire cluster assignment table in `06_PHASE_4_AUDIT.md` came from |
| 03 | `03_melting_point_vs_latent_heat.*` | `feasibility_survivors` | **RESOLVED** — was misleading (plotted all 275 rows); current code filters `passes_all` first |
| 04 | `04_feasible_candidates_highlighted.png` | `feasibility_survivors` + `pcm_database` | **RESOLVED** — same fix applies |
| 05 | `05_pcm_survivors_per_cluster.*` | `df.groupby("cluster_id").size()` | **RESOLVED** — now filters `passes_all` before counting; reports the true 29/29/29/30 (K = 4), not a flat 55 |
| 06 | `06_pcm_feasibility_scatter_and_survivors.png`, `06a_pcm_feasibility_scatter.png`, `06b_pcm_survivors_per_cluster.png` | same | **RESOLVED** — same fix applies |
| 07 | `07_bump_chart_ranks.*` | `mcdm_topk`/`mcdm_full_scores` | **Yes** — now four-method (TOPSIS/GRA/PROMETHEE/VIKOR) + consensus rank per cluster; source of the per-method ranks in `08_PHASE_6_AUDIT.md` |
| 08 | `08_method_rank_correlation_heatmap.*` | `mcdm_topk` | Yes, **but pooled across all clusters** — see the caveat below |
| 09 | `09_monte_carlo_top3_probability.*` | `monte_carlo_stability.csv` | **RESOLVED — now produced.** `09b_monte_carlo_stability.py` exists and is run (2,000 draws/cluster); this plot is populated |
| 10 | `10_rank_reversal_violin_bar.png`, `_interactive.html` | `mcdm_topk` | Yes — rank spread across methods |
| 11 | `11_agreement_plot.*` | `physics_validation_results.csv` | **RESOLVED — no longer misleading.** Phase 7 now exists and is run; the current code has an explicit in-code "BUG FIX" comment confirming it was found and fixed independently that ranking by `hours_target_met_per_year` didn't reproduce the real Spearman rho, and switched to `annual_solar_fraction`, which does |
| 12 | `12_tank_temperature_melt_fraction.*` | **hard-coded sinusoids** | **Still not data** — confirmed still true by reading the current code; this plot remains an illustrative schematic, not real `10_physics_validation.py` output, even though that script now exists and has real results elsewhere |
| 13 | `13_recommended_pcm_summary.*` | `mcdm_topk` | **Yes** — the interactive version's `customdata` carries `Tm_C`, `rho_H_MJ_m3`, `TC_W_mK`, `cycles_tested` per Top-3 PCM, all of which cross-check exactly against the committed PCM CSV |

### Plot 12 is synthetic

```python
Ta   = 28 + 14*np.sin((hrs-6)*np.pi/12)
tank = Tm - 6 + 18*np.sin((hrs-6)*np.pi/12)
melt = np.clip((tank - Tm + 5)/10, 0, 1)
```

Only `Tm` comes from real data (`feasibility["Tm_target_C"]`, which is 57 °C everywhere). The
ambient sinusoid (28 ± 14 °C) matches no Uttarakhand cluster profile. **This figure must never be
presented as simulation output** — see `09_PHASE_7_AUDIT.md`.

### The `passes_all` defect — RESOLVED (before this 2026-09 session)

Plots 03, 04, 05 and 06 used to treat every row of `feasibility_survivors_by_cluster.csv` as a
survivor. `07_feasibility_filter.py` writes **all 55 PCMs × 4 clusters = 220 rows**, each carrying
a `passes_all` boolean, specifically so the per-filter detail is auditable
(`07_PHASE_5_AUDIT.md`). Any consumer must filter on it. **Confirmed by reading the current
`generate_objective1_plots.py`: all four (`p03`-`p06`) now correctly filter with
`if "passes_all" in df.columns: df=df[df["passes_all"]]`** before doing anything else.

**Consequence:** the committed "survivors per cluster" figures now correctly report the true
per-cluster counts (29/29/29/30 in the K = 4 run — see `07_PHASE_5_AUDIT.md`), not a flat 55.

---

## `data/plots/objective1/` — the Objective 1 figure folder

`data/plots/objective1/` once held an orphaned set of K = 5, two-method figures with no generator
script. Under the shared naming scheme (`docs/PLOT_NAMING.md`, 2026-10) it is now the folder
`generate_objective1_plots.py` writes to, and it has been regenerated from the K = 4 outputs. The
older `data/plots/uttarakhand_objective1/` folder is a legacy copy that no script updates. The old
orphan set's `top3_inclusion_probability.html` was a **count** of clusters, not a Monte Carlo
probability; the real inclusion-probability plot is `09_monte_carlo_top3_probability.html`,
produced from `09b_monte_carlo_stability.py`'s output.

---

## `comparison_plots_uttarakhand.py` — RESOLVED (2026-09), now runs correctly

This section originally reported the script never ran, due to:

```python
BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
```

`..` from `era5-uttarakhand/` resolves to `PCM-Selection-ML-model/`, so every input path pointed at
`PCM-Selection-ML-model/data/processed/…`, which does not exist. **Fixed** (before this 2026-09
session) — the script's own docstring now states: "Uses `config.py` for all paths (this pipeline's
convention) rather than a relative-to-script BASE guess, since every script in `era5-uttarakhand/`
sits directly in the project root next to `data/`, not in a subfolder." Confirmed by directly
running it: `data/plots/comparison/` now exists and is populated with all eight comparison plots.

Comparisons 4 (TOPSIS vs GRA agreement) and 6 (physics validation vs MCDM rank), which this section
said "would remain inert... since Monte Carlo and Phase 7 outputs do not exist," are now populated
too — both Monte Carlo (`09b_monte_carlo_stability.py`) and Phase 7 (`10_physics_validation.py`)
have since been implemented and run. The script's own note on plot 4 explicitly documents that it's
a TOPSIS-vs-GRA agreement plot, not a literal port of another state's "Monte Carlo stability" plot —
that distinction still holds.

---

## The verification suite (`verify_01` … `verify_04`)

`VERIFICATION_METHODOLOGY.md` defines six stages, success criteria and red flags. Four scripts
implement stages 2–5.

**Path convention:** all four use **relative** paths (`"data/processed/…"`) rather than
`config.py`, so they must be run with `era5-uttarakhand/` as the working directory. This is the one
consistent deviation from the pipeline's own path discipline.

### `verify_01_preprocessing.py` — 7 plots, trustworthy

Its `07_preprocessing_summary.png` is the second-most-valuable committed artefact in the repository:

```
Input records: 493,155        Output records: 489,105        Data retention: 99.2%
Input dimensions: 36          Output dimensions: 89
Core climate variables: 6     Engineered features: 45
era5_T_amb / RHum / W_spd / P_atm / GHI / precipitation: 100.0% complete
Rows with no missing data: 489,105 (100.0%)
```

`01_climate_distributions.png` carries per-variable mean/std/min/max in its subplot titles — the
source of the cleaned-file distribution table in `04_PHASE_2_AUDIT.md` Part B.8.

### `verify_02_clustering.py` — 6 plots, trustworthy

Uses the **saved** cluster labels rather than re-fitting — a good design choice, stated in its
docstring. **Current K = 4 run: average silhouette 0.362, Davies-Bouldin 0.939,
Calinski-Harabasz 28.7, cluster sizes 10/23/9/3** — see `06_PHASE_4_AUDIT.md`. (Earlier
captures reported 0.279 for sizes 12/9/3/7/14 and 0.234 for 7/3/9/10/16, both at K = 5.)

**Feature-space caveat — RESOLVED (2026-10).** The script used to build its matrix from *every*
numeric column of `climate_signature_uttarakhand.csv` (raw indices, `_proxy`/`_true` duplicates,
PCA-block members **and** the `_z` columns), re-standardised, and its exploratory K-sweep used
`full` covariance. That double-counted every variable and produced `01_elbow_curves.png` curves
that disagreed with `bic_selection_uttarakhand.csv` (they appeared to favour K = 5). It now uses
the `_z` columns only and `covariance_type="diag"`, exactly like `05_cluster_uttarakhand.py`, so
its silhouette and K-sweep match the clustering script's own table.

### `verify_03_feasibility.py` — RESOLVED (before this 2026-09 session)

This section originally reported the script never filtered `passes_all`, reading:

```python
survivors = pd.read_csv(INPUT_SURVIVORS)     # never filters passes_all
total_survivors = len(survivors)
```

**Confirmed fixed by reading the current script** (line 39-40):
`if "passes_all" in survivors_full.columns: survivors = survivors_full[survivors_full["passes_all"]].copy()`
— filtering now happens before `total_survivors = len(survivors)`. `06_feasibility_summary.png` now reports the
true per-cluster survivor counts (117 total, 29/29/29/30), not "275 … 55 PCMs."

Its per-cluster survival-rate branch requires `all_candidates` (the PCM database) to have a
`cluster_id` column, which it never does, so `01_survival_rate_by_cluster.png` silently falls back
to plotting raw counts with a "Survival rate (%)" axis label carried over from the other branch.

### `verify_04_ranking.py` — trustworthy, with two framing caveats (one newly current)

The old `06_summary.png` (now `06_ranking_summary.png`) used to report (an earlier, two-method-era run):

```
Number of methods: 3    Methods: TOPSIS, GRA, CONSENSUS
Number of ranked candidates: 15    Number of clusters: 5
Method agreement (Spearman rho):
  TOPSIS vs GRA:       -0.930
  TOPSIS vs CONSENSUS:  0.376
  GRA vs CONSENSUS:    -0.442
Top-3 consensus candidates:  1. RT60   1. PureTemp 58   2. savE® OM55
Data completeness: 98.1%
```

**Caveat 1 (still applies):** the Spearman values are computed across the **pooled Top-3 rows
from all clusters at once** (12 rows for K = 4), not per cluster. They are not the per-cluster
inter-method agreement statistic — that is Kendall's W, from `08_mcdm_ranking.py`'s current output:
0.796/0.796/0.782/0.842 for Clusters 0-3.

**Caveat 2 — RESOLVED (2026-09), same session it was identified in.** This verify script's
coverage had fallen behind `08`'s method count: `08_mcdm_ranking.py` computes four methods
(TOPSIS+GRA+PROMETHEE+VIKOR), but `verify_04_ranking.py`'s `rank_cols` only looked at
`['topsis_rank', 'gra_rank', 'consensus_rank']`, silently omitting `promethee_rank`/`vikor_rank`
from every downstream analysis (the correlation matrix, top-3 inclusion probability, rank
reversal, and the summary panel). Fixed: `rank_cols` now includes all five columns
(`topsis_rank, gra_rank, promethee_rank, vikor_rank, consensus_rank`), with fallback rank
computation added for the two new methods (`promethee_flow` descending, `vikor_Q` ascending —
matching `08`'s own conventions) and the summary panel's pairwise-agreement text generalized to
loop over all pairs instead of three hardcoded ones. Confirmed by rerunning: `Methods:` now prints
all five columns, `06_ranking_summary.png` shows all 10 pairwise Spearman values.

---

## Earlier generations of verify summaries

An early run (a **25-row** PCM database, 5 clusters, Top-3 **RT54HC, RT55, RT64HC**, TOPSIS-vs-GRA
Spearman −1.000, "Overall Survival Rate: 500.0 %" from the old `passes_all` defect) showed the Top-3
**completely changed** when the database grew from 25 to 55 rows: direct evidence that the
recommendation is sensitive to database coverage. Those images are in git history only. The
current summaries are `verify_feasibility/06_feasibility_summary.png` and
`verify_ranking/06_ranking_summary.png` (file names per `docs/PLOT_NAMING.md`), regenerated from
the K = 4 run (4 clusters, 117 survivors, 12 ranked Top-3 rows, data completeness 98.4 %).

The results have moved several times, and the sequence is worth stating in a write-up: 25-row
database (RT54HC/RT55/RT64HC) → 55-row database, two methods (RT60 everywhere) → four methods plus
the `07b` regime-cap and TOPSIS/VIKOR fixes (K = 5, 2026-09) → **K = 4 (2026-10)**: PureTemp 58 /
n-Octacosane (C28) / PlusICE A58 for Clusters 0 and 1, PureTemp 58 / savE® OM55 / n-Hexacosane
(C26) for Cluster 2, PureTemp 53 / n-Hexacosane (C26) / Myristic acid (C14) for Cluster 3, with
Kendall's W 0.782-0.842. Database coverage, method count, bug fixes and K all move the
recommendation — evidence that any single run's numbers should be treated as provisional until
independently reproduced.

---

## Cross-check: does the plot layer agree with itself?

| Quantity | Independent sources | Agree? |
|---|---|---|
| 45 points | `A0_all_points_overview.html` markers; `A2_population_map.html` popups; `02_climate_regime_map_folium.html` popups | **Yes** |
| 493,155 input rows | `C_era5_vs_power_stats.csv` (n); `07_preprocessing_summary.png` | **Yes** |
| 4 clusters, sizes 10/23/9/3 | `02_climate_regime_map_folium.html`; `06_cluster_sizes.png`; `02_silhouette_plot.png` (k=4); `01_elbow_curves.png` vs `bic_selection_uttarakhand.csv` | **Yes** (all regenerated 2026-10) |
| 55-row PCM database | `06_feasibility_summary.png`; `05_pcm_survivors_per_cluster_interactive.html`; the committed source CSV | **Yes** |
| Top-3 per cluster | `mcdm_topk_by_cluster.csv`; `recommendation_cards.md`; `objective1/07_bump_chart_ranks.html`; `objective1/13_recommended_pcm_summary_interactive.html` | **Yes — all four** |
| Top-3 PCM properties | `13_recommended_pcm_summary_interactive.html` `customdata` vs `PCM_Properties_cleaned_mice_pmm_detailed.csv` | **Yes — exact match** |
| Spearman ρ values | `verify_ranking/06_ranking_summary.png`; `08_method_rank_correlation_heatmap_interactive.html` | **Yes** |

The plot layer is internally consistent. Where it misleads, it does so systematically (the
`passes_all` filter) rather than randomly.

---

## Summary of plotting/verification defects

| # | Defect | Severity | Fix |
|---|---|---|---|
| 1 | ~~`05d`/`05c` Folium maps centred at `[10.9, 78.5]` (Tamil Nadu)~~ | **RESOLVED** — both scripts and the committed HTML output now use `[29.7, 78.9]` | done |
| 2 | ~~Plots 03/04/05/06 and `verify_03` never filter `passes_all`~~ | **RESOLVED** — all now filter `passes_all` before use (confirmed by reading current code) | done |
| 3 | ~~`comparison_plots_uttarakhand.py`'s `BASE` includes a spurious `".."`~~ | **RESOLVED** — script now uses `config.py` for all paths and runs correctly | done |
| 4 | ~~Plot 11 titled "Simulated Performance vs MCDM Consensus Rank" while plotting TOPSIS vs consensus~~ | **RESOLVED** — Phase 7 now exists, plot 11 correctly plots simulated solar fraction | done |
| 5 | Plot 12 is hard-coded sinusoids | Medium — reads as simulation output | relabel "illustrative schematic" or remove |
| 6 | ~~`objective1/top3_inclusion_probability.html` is a count, not a probability~~ | **RESOLVED** — old orphan set replaced by the regenerated `objective1/` folder | done |
| 7 | ~~`data/plots/objective1/` has no generator in the folder~~ | **RESOLVED** — `objective1/` is now written by `generate_objective1_plots.py` | done |
| 8 | ~~`verify_02` silhouette computed on a different feature space than the GMM used~~ | **RESOLVED** — restricted to `_z` columns with `diag` covariance (2026-10) | done |
| 9 | `verify_03`'s survival-rate branch needs a `cluster_id` the PCM database never has | Low | use `len(all_candidates)` as the denominator |
| 10 | ~~Two generations of verify summaries coexist under different filenames~~ | **RESOLVED** — one summary per folder, named per `docs/PLOT_NAMING.md` | done |
| 11 | `verify_*` use relative paths, not `config.py` | Low | import `config` |
| 12 | `05c` docstring says "133 points" | Cosmetic | correct to 45 |
| 13 | `B_distributions_post.html` is 43 MB | Low | `include_plotlyjs="cdn"` and downsample |

## Status

**The QA layer (`03`, `03b`, `04c` ×2) is sound and produced the two CSVs that carry this
documentation set's evidentiary weight.** The verification suite is a genuine asset —
`verify_01` and `verify_02` in particular preserved numbers that would otherwise have been lost to
`.gitignore`. The Objective 1 figure set is usable for clustering and ranking but **should not be
used as-is for feasibility counts, physics agreement, or tank behaviour**, and the comprehensive
maps need a one-line centre fix before any of them goes in a report.


---

# Source File 12: 12_FINAL_READINESS_REPORT.md
Source: `docs/uttarakhand/12_FINAL_READINESS_REPORT.md`

# 12 — Final Readiness Report: Uttarakhand

> **Superseded (2026-12-24):** several items in this dated report are out of date. `run_all_uttarakhand.py` exists; `07` implements the corrosion veto and prints the actual row count; `L_required` includes `SHARE_PCM`.

> **Fixed (2026-12-24):** `09b_monte_carlo_stability.py` added extra noise to `f_Tm`. It is fixed and re-run; Uttarakhand Monte Carlo figures quoted below from the old run are wrong. Use `era5-uttarakhand/data/processed/pcm/monte_carlo_stability.csv`: the nominal Top-1 is in the Top-3 in 24-29% of draws (regimes 0-2) and 23% (regime 3); RT57HC and n-Hexacosane (C26) are the most stable (56-58%).

> **Superseded (2026-12-23):** Spearman rho, solar-fraction and benchmark-band figures from `10_physics_validation.py` are a legacy rank check. Current cross-check: `common_simulation/outputs_v2/RESULTS.md` (simulator unvalidated).

This file consolidates the implementation-issues list, the reproducibility audit and the overall
readiness verdict for the `era5-uttarakhand/` pipeline.

---

## Current implementation status

**Phases 1 through 8 are implemented and have been run end-to-end on real Uttarakhand data.**

| Phase | Script(s) | Status | Headline result |
|---|---|---|---|
| 1 — Data Collection | `00a`, `00b`, `01`, `01b`, `00_unzip_accum` | **COMPLETE** | 45 points `UKP_0001–UKP_0045`, 10,475,711 population, 2016–2025 |
| 2 — Combine + Tier-2 repair | `02`, `02b` | **COMPLETE** | **493,155 rows = 45 × 3,653 × 3 exactly** — zero rows lost to the 3 h match window |
| 2 QA — Raw checks | `03`, `03b`, `03b_agreement_analysis` | **COMPLETE, RESOLVED 2026-09** | Noon peaks GHI (timezone OK); post-deaccumulation-fix **GHI MBE +19.55 W/m², r = 0.759**, `03b_agreement_analysis.py` decision branch **QUANTILE_MAP** (was MBE −211.4/−602 W/m², r = 0.432/-0.03 pre-fix, branch MANUAL_REVIEW) |
| 2 — Preprocessing & QC | `04`, `04c` ×2 | **COMPLETE** | 493,155 → **489,105 rows** (99.2 %); 37 → 90 columns; **zero residual NaN** |
| 3 — Climate Signature | `04b`, `04d` | **COMPLETE** | Two-tier merge; `Tm_target` fixed at **57 °C** for every point; real per-point `elevation_m` (196-2510m) replaces the old pressure-derived `elev_proxy` |
| 4 — Regime Clustering | `05`, `05b` | **COMPLETE, K revised 2026-10** | **K = 4** (was 5), GMM **diagonal** covariance; sizes **10 / 23 / 9 / 3**; silhouette **0.362**, DB 0.939, CH 28.7 — best silhouette/CH of K = 2…10, second-best DB, most seed/subsample-stable (K = 5 was worse on all three metrics) |
| 5 — Feasibility Filtering | `06`, `07`, `07b` | **COMPLETE** | 55-candidate database; window [52, 65] °C at Tm_target=57; **29/29/29/30 survivors**; `07b`'s regime cap gives Clusters 2/3 56.51/55.16 °C, but only Cluster 3's survivor set changes. A floating-point edge in the window comparison (made Cluster 0 drop two `Tm` = 52.0 °C candidates) fixed 2026-10 |
| 6 — MCDM Ranking | `08` | **COMPLETE** | TOPSIS + GRA + PROMETHEE II + VIKOR + Borda (was TOPSIS+GRA only); **PureTemp 58 #1 in Clusters 0/1/2, PureTemp 53 in Cluster 3** (high Himalaya); Clusters 0 and 1 rank identically; Kendall's W 0.782-0.842 per cluster (was pooled TOPSIS-vs-GRA ρ = −0.930, a two-method-era figure) |
| 7 — Physics Validation | `10_physics_validation.py` | **COMPLETE, RESOLVED 2026-09** | Backward-Euler grey-box tank model, two solver bugs fixed (verified against `scipy.integrate.solve_ivp`); **0% in [54%, 84%] SF band** (actual ~12-20%) — the previous 92%/+0.124 figures were inflated by those bugs and are not valid; current per-cluster ρ ranges −0.338 to +0.105 (n = 20, all p >= 0.14; file `physics_validation_spearman.csv`), none significant; predictive validity not established. The high-elevation Cluster 3 never meets the delivery target (0 h/yr). A later Phase 3/Phase 7 tank/PCM/collector sizing reconciliation (also 2026-09) left this result essentially unchanged, confirming it as a genuine climate-vs-design finding rather than a sizing bug — see `09_PHASE_7_AUDIT.md` |
| 8 — Recommendation Cards | `09` | **CODE COMPLETE, OUTPUT REGENERATED 2026-10 (still not committed — git-ignored)** | 4 cards; #1 is PureTemp 58 in Clusters 0-2 and PureTemp 53 in Cluster 3; cards now print the regime-capped `Tm_target` actually used for ranking |

---

## Strongest components

1. **Perfect sampling coverage with zero loss at the merge.** 493,155 rows against a theoretical
   maximum of 493,155. No `(point, date, event)` failed the 3-hour match on either data source,
   across 45 points and 3,653 days.

2. **The clear-sky cross-source agreement is a genuinely strong validation result.**
   MBE +5.314 W/m², r = **0.9923** against NASA POWER. Because `era5_GHI_clearsky` is computed
   locally by pvlib at the pipeline's own coordinates, instants and altitude, this single number
   simultaneously validates the point coordinates, the sun-event time matching, the nearest-hour
   lookup, the ERA5 grid snapping and the 1200 m altitude assumption's effect on the Ineichen
   model. It also isolates the GHI problem to the de-accumulated field.

3. **The Tier-2 repair worked and paid off.** 45/45 points, 0 skipped, 164,385 point-days, zero new
   downloads. It insulated the clustering matrix's entire temperature and solar block from the ERA5
   GHI magnitude anomaly — the canonical `GHI_daily_kWh`, `kt_mean`, `kt_std`, `SAI`,
   `cloudy_frac`, `CCI`, `DTR`, `Ta_*`, `HDD18`, `CDD24` and `seasonality` all come from NASA POWER.
   This is the single largest practical benefit of the two-tier design.

4. **Surgical preprocessing.** 99.2 % retention, with the only losses being exactly the
   4,050-row structural lag warm-up (45 × 3 × 30), and 100 % complete cases afterwards.

5. **Spatially coherent clusters found without clustering on geography.** `lat`/`lon` are excluded
   from the clustering matrix by construction, yet the four regimes are geographically contiguous
   and their temperature ordering is monotone (C0 24.7 °C > C1 20.5 > C2 19.2 > C3 13.8 °C, an
   ~11 K span), mirrored by mean elevation (~320 → 1,090 → 1,300 → 2,220 m). That is a real result
   for the signature's discriminating power.

6. **Honesty is built into the code, not retrofitted.** `07_feasibility_filter.py` lists the three
   Table-12 filters it does *not* apply. `07b_charging_feasibility.py` opens with "IMPORTANT
   HONESTY NOTE — read before using this" and calls itself "a HEURISTIC PROXY, not a real collector
   thermal model." `08_mcdm_ranking.py` calls its AHP weights "an honest placeholder, not a claimed
   AHP result" and contains a purpose-built diagnostic that detects and explains the
   identical-#1-across-clusters outcome, offering two honest reporting options. This is unusual and
   should be credited.

7. **The verification suite preserved the run.** With `data/raw/`, `data/processed/` and
   `data/preprocessed/` all git-ignored, `verify_01`…`verify_04` and the Objective 1 plot set are
   the only surviving record of what the pipeline produced. Every observed number in this
   documentation set was recovered from them.

---

## Weakest components — items 1-5 RESOLVED (2026-09), kept as a historical record of what was found

1. **~~The ERA5 all-sky GHI is roughly an order of magnitude below physical expectation~~ RESOLVED.**
   Confirmed mechanism: `deaccumulate()` assumed ERA5's old cumulative-since-reset convention; the
   CDS/cfgrib pipeline actually delivers per-step values, so `diff()` computed a "delta of hourly
   totals." Fixed to return the raw value directly. Noon GHI now ≈683 W/m² (was ≈61); cross-source
   agreement is now MBE +19.6 W/m², r=0.759 (was MBE −211.4/−602 W/m², r=0.432/-0.03 across two
   pre-fix runs). See `04_PHASE_2_AUDIT.md` Part A.3.

2. **~~Phase 5 and Phase 6 produce zero climate differentiation.~~ RESOLVED.** The root cause was a
   real bug in `07b_charging_feasibility.py`'s regime-cap normalization, not an inevitable
   consequence of a constant `Tm_target`. Fixed: in the K = 4 run the high-elevation Cluster 3
   (Tm_target = 55.16 °C, 30 survivors, #1 = PureTemp 53) genuinely differs; Cluster 2 (56.51 °C)
   differs in its Top-2/3; Clusters 0 and 1 (57 °C, 29 survivors each) still rank identically.

3. **TOPSIS and GRA's pooled anti-correlation (ρ = −0.930) was itself partly a bug artifact —
   RESOLVED.** TOPSIS was applying an inconsistent second normalization on top of the shared
   min-max-normalized matrix the other three methods (GRA/PROMETHEE/VIKOR) use — fixed. The current
   four-method Kendall's W is 0.782-0.842 per cluster, a materially healthier agreement picture.
   VIKOR's compromise check (also fixed — it was only testing one of two standard conditions) now
   correctly reports genuine ties as compromise sets (Clusters 2 and 3) rather than false winners.

4. **~~The 850 hPa pressure bound is mis-specified~~ — the bound itself is still open, but it no
   longer contaminates elevation.** `era5_P_atm`'s 37.1% one-sided NaN/imputation issue is real and
   still unfixed for that column specifically, but `elev_proxy` (which used to be built from it) has
   been replaced entirely by real `elevation_m` (ERA5 geopotential), which is no longer a PCA-block
   member derived from pressure.

5. **~~No per-point elevation, and three inconsistent altitude assumptions~~ RESOLVED (mostly).**
   `00c_attach_elevation.py` now attaches real per-point elevation (196-2510m) used by `02`'s solar
   geometry and `04b`'s signature. One inconsistency remains, smaller than before: `00b_build_
   suntimes.py` still uses a flat 0m altitude for sun-event timing, not yet updated to use
   `elevation_m` — a minor, still-open gap (see `03_PHASE_1_AUDIT.md`).

6. **~~K = 5 exceeds the source files' own recommendation~~ RESOLVED (2026-10).** K was re-chosen
   from the selection table as **K = 4**, inside the "realistically 2-4" range — but Cluster 3 still
   has only 3 points carrying 3.2 % of population (see `06_PHASE_4_AUDIT.md`).

7. **Soft membership collapsed to 1.000 for all 45 points**, so the stated reason for choosing GMM
   over K-Means (partial membership at regime boundaries) is not realised in this run.

8. **No committed bootstrap stability and no external climate classification.** Phase 7 and Monte
   Carlo now exist (both give weak-agreement results), and the K = 4 choice was checked once by hand
   with a subsample ARI (mean 0.90), but the partition still has no external validation.

9. **59.1 % of the PCM database's flagged property cells are MICE-RF-PMM estimates**, and three of
   the five MCDM criteria (`TC_W_mK` 34–39/55 imputed, `cycles_confidence` 48/55,
   `rho_H_MJ_m3` 14/55) rest substantially on them. `09`'s caveat text attributes this only to "the
   literature-added candidates", which understates it — all 55 rows carry at least one imputed
   property.

---

## Implementation issues — consolidated and ranked

### Fixed, recorded in-code

1. **`09_recommendation_cards.py` medoid index bug.** `.iloc[]` was used on a label returned by
   `idxmin()` on a boolean-filtered, un-reset dataframe, throwing `IndexError` once the label
   exceeded `len(members)`. Fixed to `.loc[]`, with the reason recorded in a comment. This is the
   only bug-fix history preserved anywhere in the pipeline's code.

### RESOLVED 2026-09 (were "Open, high priority")

2. **~~`deaccumulate()`'s assumption is unverified~~ RESOLVED.** The verification this section
   prescribed was carried out: opened the raw `*_accum.nc` files (2016/2020/2025), confirmed the
   CDS/cfgrib pipeline delivers per-step values, not cumulative-since-reset — `diff()` was computing
   a "delta of hourly totals." Fixed. `era5_LW_down`'s 73.7%-below-floor fingerprint (the second
   independent symptom this section names) no longer appears in `C_qc_flag_counts.csv` post-fix.

3. **~~The measured cross-source disagreement is never acted upon.~~ RESOLVED — and the "no
   agreement-analysis script" premise was inaccurate even before the fix.** `03b_agreement_
   analysis.py` exists and computes a bias-decision branch; it just used to conclude
   `MANUAL_REVIEW` (given the pre-fix GHI disagreement) rather than `QUANTILE_MAP`. Post-fix, its
   decision is `QUANTILE_MAP` (MBE +19.6 W/m², r=0.759).

4. **`era5_P_atm`'s 850 hPa lower bound** still destroys 37.1% of that column, one-sidedly — this
   specific fix (widen the bound, or otherwise) has NOT been applied and remains genuinely open.
   What HAS changed: it no longer feeds `elev_proxy`/the clustering matrix, since elevation now
   comes from `00c_attach_elevation.py`'s real per-point value instead.

5. **~~Constant `Tm_target = 57 °C` produces identical results across all regimes.~~ PARTLY
   RESOLVED.** `07b_charging_feasibility.py` was already being run before `07` — the remedy this
   section suggested — but a normalization bug made it a no-op. Fixed; in the K = 4 run Clusters 2/3
   get a real, lower `Tm_target`. Clusters 0 and 1 still share 57 °C and an identical ranking.

6. **Three of the five plan Table-12 filters are unimplemented** — 5th-percentile-day charging
   feasibility, corrosion veto, safety exclusion. Additionally, **the corrosion veto could not
   activate even if implemented**: all 55 candidates are organic, so `corrosion_class` is
   `low_organic` for every row. `NEXT_STEPS.md`'s expectation that the veto would "bite for
   high-monsoon-humidity Uttarakhand clusters" cannot be realised with this database.

7. **29-30 survivors per cluster still exceeds the pipeline's own comfort bound** (`07` status
   `HIGH` above 25; `VERIFICATION_METHODOLOGY.md` wants 10–50 % survival, actual 52.7-54.5 %). The 13 K-wide melting window admits over half the database in every cluster —
   this width itself, not the now-fixed identical-count bug, is the remaining open item.

### Open, medium priority

8. **The Hampel filter flagged 10.0 % of `era5_cloud_cover` and 6.6 % of `era5_GHI`** — a known
   weakness of univariate MAD filtering on bounded bimodal and high-variance-by-nature variables.
   111,813 values across five columns were replaced by imputation. Clouds are weather, not errors.

9. **Imputed and flagged climate cells are unmarked in the output.** 111,813 Hampel-NaN'd plus
   182,899 bounds-NaN'd values were imputed with no `{col}_imputed` flag. The *PCM* database carries
   such flags; the climate data does not.

10. **~~`RH_mean`/`wind_mean` reach the clustering matrix from the ERA5 side while Tier-2
    equivalents sit unused~~ RESOLVED, but not via a missing `CANON_MAP` entry (it already existed).**
    The real bug was a `_proxy`-suffix naming mismatch in the Tier-1 fallback columns; fixed. Both
    are now genuinely canonical NASA POWER values for every point (100% Tier-2 coverage).

11. **`GHI_mean` is still the one solar column the Tier-2 repair does not cover** (no `_proxy`
    suffix, no `CANON_MAP` entry) — structurally unchanged, but this no longer matters in practice
    since the underlying ERA5 GHI anomaly it used to carry is fixed (item 2 above).

12. **~~`int_wind_x_TaMinusTsoil` reduces algebraically to `3.0 × wind_mean`~~ RESOLVED.** This term
    has been removed entirely (before the 2026-09 session) — the signature now has 4 interaction
    terms, not 5, and wind is no longer double-weighted.

13. **No canonical cluster relabelling.** Cluster IDs come straight from `fit_predict` and are
    stable only because `random_state=42` is fixed. Any change to the signature matrix, the selected K
    or the sklearn version can permute them and silently invalidate the `cluster_id`-keyed joins in
    `07`, `08` and `09` — none of which verify provenance.

14. **`monsoon_index` uses JJAS while `SEASON_MAP` uses JJA.** Unreconciled, and `monsoon_index` is
    in the clustering matrix.

15. **`T_mains_est_C = Ta_mean − 2.0` is unsourced**, and `L_required` has no PCM
    fractional-contribution (`SHARE_PCM`) factor — the PCM is implicitly assumed to supply the whole
    night load. Non-binding in this run, but both should be stated.

16. **Plotting/verification defects** — the Tamil-Nadu map centre, the four `passes_all`-blind
    plots, the formerly never-run `comparison_plots_uttarakhand.py` (fixed 2026-09), the mislabelled agreement plot and the
    synthetic tank plot. All thirteen are tabulated in
    `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`.

### Open, low priority

17. **`get_solarposition()`'s method is not pinned** in `02` while it *is* pinned in `00b`.
18. **`avg_sdirswrf`'s three-name matcher applies one unit convention to three fields** — a latent
    3600× hazard if `fdir` were ever matched.
19. **Bounds in `02` are narrower than in `04` and counted nowhere** — the `T_amb < −5 °C` cut in
    particular is state-inappropriate.
20. **`CSI = 0` is three-way ambiguous**; **`DHI` is a closure residual**; **`ETR` is computed and
    discarded**.
21. **Matched timestamps are not persisted**, so per-row temporal match quality is unauditable.
22. **`Tm_target_C` is a zero-variance column** in the clustering matrix.
23. **Stale text**: `NEXT_STEPS.md` and `07`'s warning string say "25 rows" for a 55-row database;
    `05c`'s docstring says "133 points"; `03_plots_raw.py`'s docstring cites northeast-monsoon
    climatology; `05_cluster_regions.py` cites plan v2.0 while everything else cites v3.0;
    `config.py` carries three dead paths; `PCM_data/01_preprocess.py`'s docstring describes an
    18-row dataset.

---

## Reproducibility audit

| Item | Status | Notes |
|---|---|---|
| Random seeds | **PASS** | `random_state=42` on GMM, K-Means, `IterativeImputer`, the `impute_zone` KMeans, and PCA |
| Path anchoring | **PASS (numbered scripts)** / **FAIL (verify + plot scripts)** | Every `0*.py` imports `config.py`; `verify_01`…`verify_04` and `generate_objective1_plots.py` use relative or hand-built paths |
| Download resumability | **PASS** | Status CSVs + on-disk size checks for both ERA5 and POWER; flushed after every entry |
| Deterministic sampling design | **PASS** | GADM + WorldPop + a fixed ERA5-aligned 0.25° lattice reproduce the same 45 points |
| API parameters | **PASS** | CDS variable lists, POWER parameter strings and the hour-window computation are all in version-controlled `.py` files |
| Time ranges | **PASS** | 2016-01-01 → 2025-12-31 hard-coded consistently in five scripts |
| Output naming | **PASS** | Consistent `{artifact}_uttarakhand.csv` convention |
| Scaler persistence | **PASS** | `scalers.pkl` written by `04` step 12 |
| **GMM / StandardScaler persistence** | **FAIL** | Neither `04b`'s `StandardScaler` nor `05`'s fitted `GaussianMixture` is saved. Re-running Phases 5–8 requires re-fitting from scratch. |
| **sklearn version recorded** | **FAIL** | No output CSV carries a version column |
| **Canonical cluster relabelling** | **FAIL** | Cluster IDs are seed-dependent only |
| **Cross-phase provenance checks** | **FAIL** | `07`, `08` and `09` join on `cluster_id` with no fingerprint verification that inputs came from the same `05` run |
| **`requirements.txt` / lockfile** | **FAIL** | None in `era5-uttarakhand/`; only a prose `pip install` line in `README.md` |
| **Full-chain orchestration script** | **NOT PRESENT** | No `run_all_uttarakhand.py`; scripts must be run manually in order |
| **`method=` pinned for solar position** | **PARTIAL** | Pinned in `00b`, not in `02` |
| ERA5 dataset version | **PARTIAL** | Not pinned beyond the CDS API; no download-date manifest per file |
| Download dates | **PARTIAL** | Status CSVs carry per-event timestamps, but they are git-ignored |
| **Outputs committed** | **FAIL** | `data/raw/`, `data/processed/` and `data/preprocessed/` are all git-ignored. `qc_report.txt`, `pca_loadings.csv`, `vif_report.csv`, `bic_selection_uttarakhand.csv`, `cluster_profiles_uttarakhand.csv`, `mcdm_topk_by_cluster.csv` and `recommendation_cards.md` are all absent from the repository. |
| Logging | **PARTIAL** | Console output is informative and `qc_report.txt` is comprehensive — but neither is committed |

### The three reproducibility gaps that matter most

1. **No committed outputs.** The `.gitignore` is defensible for `data/raw/` (gigabytes), but it also
   excludes every small, high-value artefact: `qc_report.txt` (the step-13 verdict),
   `pca_loadings.csv` (whose `elevation_m` weight `NEXT_STEPS.md` used to ask the student to
   inspect — that check has since been done and recorded, but the file itself is still
   uncommitted), `bic_selection_uttarakhand.csv` (the K-selection evidence),
   `cluster_profiles_uttarakhand.csv` (the population-weighted profiles that go straight into the
   results section), `mcdm_topk_by_cluster.csv` (which carries Kendall's W) and
   `recommendation_cards.md` (the results section itself). **A `!data/processed/**/*.csv` exception,
   or a `docs/uttarakhand/artifacts/` copy of the ~10 small result files, would close this at
   negligible cost** and would remove the need to recover numbers from plot internals.

2. **No model persistence and no canonical relabelling.** Together these mean Phase 4's output is
   only reproducible by re-running the fit, and any perturbation can permute cluster IDs that three
   downstream scripts join on without checking.

3. **No pinned environment.** With `IterativeImputer` still an experimental sklearn API and
   `get_solarposition()`'s default method unpinned, a version drift can change results silently.

### Recommended fixes, in order of effort-to-impact

1. **Commit the ~10 small result CSVs** (or add a `.gitignore` exception for them). Zero code
   change; the single largest improvement to auditability.
2. **Add `requirements.txt`** — `pip freeze > requirements.txt`. Zero code change.
3. **Pin `get_solarposition(method="spa")`** in `02_combine_uttarakhand.py`. One line.
4. **Add `df = df[df["passes_all"]]`** to the four feasibility plots and `verify_03`. One line each.
5. **~~Fix `TN_CENTER`~~ RESOLVED** — `05d`/`05c` now use `[29.7, 78.9]` (Uttarakhand's centroid),
   confirmed in both the code and the committed HTML output.
6. **Fix `comparison_plots_uttarakhand.py`'s `BASE`** — drop the spurious `".."`. One line.
7. **Save `scaler` and `gmm` via `joblib`** in `04b`/`05`, and record `sklearn.__version__` in every
   output CSV.
8. **Relabel clusters canonically** (e.g. by ascending mean latitude) immediately after the GMM fit.
9. **Add `RH_mean` and `wind_mean` to `04b`'s `CANON_MAP`.** Two dictionary entries.
10. **Widen the `era5_P_atm` lower bound**, or attach real per-point elevation (plan "Repair 2").
11. **Verify `deaccumulate()`** against a raw `*_accum.nc` file.
12. **Add a `run_all_uttarakhand.py`** in dependency order: `02 → 02b → 04 → 04b → 05 → 06 → 07 →
    08 → 09`.

---

## What can already be used in the thesis

- The full Phase 1–6 + 8 methodology description.
- The **45-point population-weighted, ERA5-lattice-aligned, sun-event-aligned sampling design**,
  with its 10,475,711-person coverage and the verified 493,155-row full-coverage result.
- The **two-tier climate signature** and the Repair-1 rationale — including the demonstrable finding
  that Tier 2 insulated the clustering matrix from the pipeline's largest data defect.
- The **K = 4 clustering result** with its selection table, sizes, populations, geographic extents
  and the temperature/elevation-ordered profile — plus the genuinely interesting observation that
  spatially coherent regimes emerged *without* clustering on geography.
- The **55-row PCM database** with its full composition and its verified 59.1 % imputation
  footprint.
- The **feasibility filter design**, with the three unimplemented Table-12 filters named explicitly.
- The **MCDM methodology** — Gaussian Tm fitness, entropy/AHP blending, TOPSIS + GRA, Borda,
  Kendall's W — with the AHP component correctly described as a placeholder.
- **UPDATED (2026-09):** the identical-#1-across-regimes finding no longer holds as originally
  stated — it was traced to a real bug (`07b`'s regime-cap normalization error), now fixed. In the
  K = 4 run the high-elevation Cluster 3 gets a genuinely different #1 (PureTemp 53); Clusters 0-2
  share PureTemp 58 as a real finding, not a bug artifact.
- Every caveat in this documentation set, stated plainly (and updated where resolved).

## What cannot yet be claimed (updated 2026-09 — several items below ARE now resolved)

- ~~That any absolute solar-irradiance figure from this pipeline is correct.~~ **Now largely
  claimable** — the GHI deaccumulation bug is fixed and independently verified against NASA POWER
  (r=0.759). The ERA5 pressure/`era5_P_atm` 850 hPa truncation remains a separate, still-open issue
  for anything reading that column.
- ~~That different Uttarakhand climate regimes require different PCMs — this run shows the
  opposite.~~ **Partially resolved**: the high-elevation Cluster 3 now gets a different PCM
  (Tm_target = 55.16 °C vs 57 °C); Clusters 0-2 sharing a pick is a legitimate finding for those
  three regimes specifically, not evidence against the framework generally.
- That the Top-3 ranking is stable, externally validated, or physics-confirmed — **still true**;
  Monte Carlo now quantifies stability (best Top-3 inclusion 36.4-39.3 % per cluster) and physics
  validation now runs (0% within the literature benchmark band, per-cluster ρ −0.338 to +0.105,
  all p >= 0.14) —
  both are honest, weak-agreement results, not confirmation.
- ~~That RT60 is a clear winner~~ — RT60 is no longer even the consensus pick in the current
  four-method run (PureTemp 58/53 are). The current pick is decided across four methods with
  Kendall's W 0.782-0.842, materially more agreement than the old two-method Borda tie.
- That the K = 4 partition is externally valid (no Köppen-Geiger) — still true. Its internal
  stability was checked once by hand (subsample ARI mean 0.90), but no stability check is part of
  the pipeline.
- That AHP informed the weights (it did not — entropy weights were blended with a fixed placeholder prior) — still true.
- ~~That soft cluster membership captured boundary behaviour (all 45 points came back at 1.000).~~
  **Marginally improved**: `covariance_type` was fixed from `full` to `diag` (addressing genuine
  overdetermination), but all 45 points have membership 1.000 in the K = 4 run — the practical
  finding is unchanged, see `06_PHASE_4_AUDIT.md`.

## Prerequisites for a final, non-provisional result

Items 1, 2, 3 (elevation half) and 5 below are now **RESOLVED (2026-09)** — kept as a record of
what was required and confirming it was done. Item 3's `era5_P_atm` bound itself and item 4 remain
open.

1. **~~Verify and, if necessary, fix `deaccumulate()`~~ RESOLVED.** The raw `*_accum.nc` files were
   inspected (2016/2020/2025); the bug was confirmed and fixed. See `04_PHASE_2_AUDIT.md` Part A.3.
2. **~~Break the constant-`Tm_target` degeneracy~~ RESOLVED.** `07b` was already being run before
   `07`; its regime-cap normalization bug was found and fixed instead. Clusters 2/3 (K = 4) now get
   a real, differentiated `Tm_target`.
3. **Fix the `era5_P_atm` bound** — still open, not touched by the 2026-09 fixes. **Attach real
   elevation — RESOLVED** via `00c_attach_elevation.py` (196-2510 m from ERA5 geopotential); the
   clustering has since been re-run on the corrected signature and K re-chosen as 4 (sizes
   10/23/9/3).
4. **Commit the small result CSVs** so the numbers in a paper are traceable to files rather than to
   plot internals — still open; `data/processed/` remains git-ignored.
5. **~~Implement a minimal Phase 7~~ RESOLVED.** `10_physics_validation.py` exists, has been run,
   and had two solver bugs fixed — see `09_PHASE_7_AUDIT.md`. It did not end up being where regime
   differentiation appeared (that came from the `07b` fix instead), but it does provide independent
   physics-based validation with an honest negative benchmark-match result.

---

## Final verdict

**UPDATED (2026-09) — this section previously described the pre-fix state of the pipeline; every
verdict below has been revised to match the "Weakest components" and "Implementation issues"
sections above, which already reflect the 2026-09 fixes.**

**READY, WITH SMALL REMAINING OPEN ITEMS — Phases 1 through 4.** The sampling design, the merge
(with `deaccumulate()` now verified and fixed), the Tier-2 repair, the two-tier signature and the
clustering are methodologically sound, well documented in-code, and produced clean, internally
consistent, cross-checkable results. K was re-chosen as 4 in 2026-10 (inside the source files'
own "realistically 2-4" range, best DB/CH and most stable). Remaining open items (the 3-point
Cluster 3, the still-unfixed 850 hPa `era5_P_atm` bound, no committed stability script) are
specific and documented, not blocking.

**LARGELY READY — solar-magnitude claims.** The ERA5 all-sky GHI deaccumulation bug (roughly an
order-of-magnitude deflation) is fixed and independently verified against NASA POWER
(MBE +19.6 W/m², r = 0.759, was MBE −211.4/−602 W/m², r = 0.432/-0.03). The remaining open item is
`era5_P_atm`'s own 850 hPa lower bound, which still one-sidedly truncates 37.1% of that column for
any use other than the clustering matrix (which no longer derives elevation from it).

**READY, WITH A HONEST NEGATIVE/PARTIAL FINDING — Phases 5 and 6.** The identical-survivors,
identical-#1-everywhere result was traced to a real bug in `07b_charging_feasibility.py`'s
regime-cap normalization (dividing away its own signal), not an inevitable consequence of the
constant Phase-3 `Tm_target=57C`. Fixed: in the K = 4 run Cluster 3 (`Tm_target` = 55.16 °C) gets
its own survivor set and a different consensus #1 (PureTemp 53 vs. PureTemp 58 elsewhere), and
Cluster 2 (56.51 °C) a different Top-2/3. Clusters 0 and 1 share `Tm_target` = 57 °C and an
identical ranking — a legitimate finding, not a bug. The four-method MCDM stack
(TOPSIS+GRA+PROMETHEE II+VIKOR) with Kendall's W 0.782-0.842 per cluster replaces the old two-method
Borda tie at pooled ρ = −0.930.

**IMPLEMENTED AND RUN, WITH AN HONEST NEGATIVE RESULT — Phase 7.** `10_physics_validation.py` is
implemented, was run, and had two solver bugs fixed (a backward-Euler numerator error and a
one-directional latent-heat accumulator). The corrected result — 0% of simulations land in the
54-84% literature solar-fraction benchmark band, actual ~12-20%, per-cluster Spearman rho −0.338 to
+0.105 with none significant — is a genuine, reportable finding once the bugs were fixed, not
evidence the model is still broken.

The pipeline's defining characteristic is that **it documents its own limitations in code rather
than in retrospect** — the unimplemented filters, the heuristic proxy, the placeholder AHP weights,
and the constant-`Tm_target` diagnostic were all self-declared even before they were fixed. The
main remaining gap is the still-open `era5_P_atm` 850 hPa bound and the absence of committed result
CSVs, both documented above as specific, addressable items.


---

# Source File 13: 13_LITERATURE_MAPPING.md
Source: `docs/uttarakhand/13_LITERATURE_MAPPING.md`

# 13 — Literature Mapping

> **2026-11-10 note (citation status, checked against `.claude/Sources/references.bib`; nothing invented).** The bib already holds entries for TOPSIS (`Hwang1981`), PROMETHEE (`Brans1985`, flagged VERIFY), VIKOR (`Opricovic2004`, `Opricovic1998`, flagged VERIFY), GRA (`Deng1982`), AHP (`Saaty1980`), SPA (`Reda2004`), clear-sky (`Ineichen2002`), MICE (`vanBuuren2011`) and quantile mapping (`Cannon2015`, flagged VERIFY); this document does not cite them yet. Not in the bib: Borda / Saari aggregation and Shannon / Zeleny entropy weighting. Clustering caveats: `Baudry2010CombiningMixtureComponents`, `Baldo2022WeatherRegimesProbabilistic`, `Babanov2023WeatherRegimeClustering` (Babanov, Semenov and Mokhov).

> **Consolidation note.** Temporal- and spatial-processing justifications now live in
> `03_PHASE_1_AUDIT.md`; ERA5 de-accumulation, solar geometry, derived solar variables,
> cross-source validation and quality control now live in `04_PHASE_2_AUDIT.md`; the climate
> signature's feature-to-PCM-property mapping now lives in `05_PHASE_3_AUDIT.md`. This file records
> only what the Uttarakhand source files actually cite, and what must be added.

## Method

Every entry below was checked against the **contents of `era5-uttarakhand/`** — the Python scripts,
their docstrings and comments, and the five markdown files (`README.md`, `README_PREPROCESSING.md`,
`PREPROCESSING_STEPS.md`, `NEXT_STEPS.md`, `VERIFICATION_METHODOLOGY.md`). Nothing was asserted from
general knowledge and nothing was imported from another state's documentation.

The governing plan document (`Objective1_PCM_Climate_Framework_Plan_v3`, cited in-script as "plan
v3.0") is **not present inside `era5-uttarakhand/`**. Every plan reference is therefore recorded as
*"cited by the script"*, not verified against the document.

---

## The complete citation footprint of `era5-uttarakhand/`

This is the headline finding of this file, and it is short.

**Exactly three author-year literature citations appear anywhere in the Uttarakhand pipeline:**

| Citation | Where | Context |
|---|---|---|
| **Al-Mamun 2023** | `07b_charging_feasibility.py`, line 58 | "roughly consistent with Al-Mamun2023's cited FPC 25-100C operating band" — justifying the 70 °C `REFERENCE_GOOD_DAY_TEMP_C` ceiling |
| **Barqawi et al. 2025** | `10_physics_validation.py`, line 21 | "ODE structure — already extracted in your Sources/Barqawi2025DynamicSimulationPCM_SWH_summary.md" — 3-phase lumped-enthalpy tank simulation basis |
| **Avargani et al. 2021** | `04b_climate_signature.py` | Justifying the domestic SWH draw basis |

Every other methodological choice in `era5-uttarakhand/` either cites a software package (`pvlib`),
a plan section/table, or is un-cited in the code.

---

## Component -> implementation -> source mapping

| Component | Implementation | Supporting source | Status in `era5-uttarakhand/` |
|---|---|---|---|
| ERA5 reanalysis as climate backbone | Phase 1–2 | Hersbach et al. (2020), *QJRMS* | Plan-sourced; not cited in code |
| NASA POWER as cross-check | Phase 1–2 | NASA POWER project documentation | Plan-sourced; not cited in code |
| Sun-event times (sunrise/noon/sunset) | `00b_build_suntimes.py` | Reda & Andreas (2004), *Solar Energy* (SPA) | Implementation uses `pvlib.solarposition.sun_rise_set_transit_spa` with `method="spa"` pinned. Method is standard; citation **not present in code** |
| Clear-sky GHI | `02_combine_uttarakhand.py` | Ineichen & Perez (2002), *Solar Energy* | Implementation uses `pvlib.clearsky.ineichen` with default Linke turbidity. **Strong validation result** ($r = 0.9923$, MBE $+5.3\text{ W/m}^2$). Citation **not present in code** |
| Sun-event-aligned sampling | `00b`, `02` | Project-original sampling design | Uncited; novel framing |
| `elevation_m` from ERA5 geopotential (was `elev_proxy` from surface pressure) | `00c_attach_elevation.py`, `04b_climate_signature.py` | Geopotential-to-height conversion (WMO standard gravity) | RESOLVED 2026-09 — real elevation replaced the pressure-ratio proxy. Uncited in code; standard physics |
| 13-step preprocessing sequence | `04_preprocess_uttarakhand.py` | Standard ML/data-science pipeline | Plan-sourced ("Section 5"); no literature citations in script |
| Hampel outlier filter | `04` step 4 | Pearson (2002) / Hampel (1974) | Standard method; uncited in code |
| Hierarchical imputation chain | `04` step 5 | MICE (van Buuren & Groothuis-Oudshoorn 2011) | Implementation uses `sklearn.experimental.enable_iterative_imputer` + `IterativeImputer`. Citation **not present in code** |
| Yeo-Johnson transform diagnostic | `04` step 8 | Yeo & Johnson (2000), *Biometrika* | Used as diagnostic only; uncited in code |
| Savitzky-Golay filter diagnostic | `04` step 9 | Savitzky & Golay (1964), *Anal. Chem.* | Used as diagnostic only; uncited in code |
| Gaussian Mixture Model clustering | `05_cluster_uttarakhand.py` | Standard GMM (Duda & Hart 1973; McLachlan & Peel 2000) | `sklearn.mixture.GaussianMixture` with `diag` covariance (changed from `full` — was overdetermined for 45 samples), `n_init=5`/`n_init=10`. Uncited in code |
| BIC / Silhouette model selection | `05` | Schwarz (1978) / Rousseeuw (1987) | Standard heuristics; uncited in code |
| MICE + PMM PCM database imputation | `PCM_data/01_preprocess.py` | van Buuren (2018) | Applied upstream on the 55-row PCM database; uncited |
| Gaussian $T_m$-fitness transform | `08_mcdm_ranking.py` | Project-original fitness transformation | Plan-sourced ("Section 9.2"); uncited |
| Entropy weight calculation | `08` | Shannon (1948) | Standard entropy formula; uncited in code |
| AHP prior weighting | `08` | Saaty (1980) | Docstring: "an honest placeholder, not a claimed AHP result." Uncited |
| TOPSIS ranking | `08` | Hwang & Yoon (1981) | Implemented; uncited in code |
| Grey Relational Analysis ($\zeta = 0.5$) | `08` | Deng (1982) | Implemented; uncited in code |
| Borda-count consensus | `08` | Borda (1781) | Implemented; uncited in code |
| Kendall's W | `08` | Kendall & Babington Smith (1939) | Plan v3.0 §9.5 cited for interpretation; statistic uncited |
| Flat-plate collector 25–100 °C operating band | `07b` | **Al-Mamun 2023** | The pipeline's only substantive citation in Phase 5/7 |
| Annual solar fraction 54–84 % benchmark | `10_physics_validation.py` | plan Table 16; Barqawi 2025 | RESOLVED 2026-09: two solver bugs fixed (backward-Euler numerator error, one-directional latent-heat accumulator), verified against `scipy.integrate.solve_ivp`. Corrected result: 0% of simulated runs land within this benchmark band (actual ~12-19%) — the previously-cited 92% was inflated by those bugs. A later sizing reconciliation (tank/PCM mass and collector area matched to Phase 3's own household sizing instead of an independently literature-cited size) left the result essentially unchanged, confirming a genuine climate-vs-design finding rather than a residual sizing bug — see `09_PHASE_7_AUDIT.md` |
| Grey-box lumped-enthalpy tank model | `10_physics_validation.py` | Barqawi et al. (2025) dynamic simulation | Implemented with implicit Backward Euler integration; see `09_PHASE_7_AUDIT.md` |

---

## Uttarakhand-specific literature note

**No Uttarakhand-specific or Himalayan-specific climate reference appears anywhere in `era5-uttarakhand/`.** The state-specific reasoning that does exist is stated as geographic domain knowledge in prose:

- Doon Valley vs Terai plains vs Chamoli/Pithoragarh high Himalaya elevation gradients (`05_cluster_uttarakhand.py` docstring).
- Real per-point elevation (196-2510 m, from ERA5's geopotential field) for solar geometry
  (`00c_attach_elevation.py`, `02_combine_uttarakhand.py`) — the 1200 m flat approximation survives
  only as a fallback for a point missing `elevation_m`.
- Monsoon JJA definition for northern India (`02_combine_uttarakhand.py` `SEASON_MAP`).

---

## Minimum citations to add before paper submission

To make the paper submission-ready, add BibTeX entries for:

1. **ERA5 Backbone**: Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049.
2. **NASA POWER**: Zhang, T., et al. (2014). NASA POWER release 8.
3. **Solar Geometry (pvlib / SPA)**: Reda, I., & Andreas, A. (2004). Solar position algorithm for solar radiation applications. *Solar Energy*, 76(5), 577–589.
4. **Ineichen Clear-Sky**: Ineichen, P., & Perez, R. (2002). A new airmass independent formulation for the Linke turbidity factor. *Solar Energy*, 73(3), 151–157.
5. **pvlib Software**: Holmgren, W. F., Hansen, C. W., & Mikofski, M. A. (2018). pvlib python: a python package for modeling solar energy systems. *Journal of Open Source Software*, 3(29), 884.
6. **Physics Tank Model**: Barqawi, F. A. (2025). Dynamic simulation of PCM thermal storage for solar water heating. *Muthanna Journal of Engineering and Technology*, 13(3), 1–14.
7. **MCDM Frameworks**:
   - TOPSIS: Hwang, C. L., & Yoon, K. (1981). *Multiple Attribute Decision Making*. Springer-Verlag.
   - GRA: Deng, J. L. (1982). Control problems of grey systems. *Systems & Control Letters*, 1(5), 288–294.
   - MICE: van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate Imputation by Chained Equations in R. *Journal of Statistical Software*, 45(3), 1–67.


---

# Source File 14: CONSOLIDATION_SUMMARY.md
Source: `docs/uttarakhand/CONSOLIDATION_SUMMARY.md`

# Documentation Consolidation Summary — Uttarakhand

## What this folder is

A complete audit trail of `PCM-Selection-ML-model/era5-uttarakhand/`, structured to match the
Rajasthan documentation set: **phase audits with all conceptual and methodological justification
embedded where the method is actually used**, rather than scattered across standalone concept
files.

Every state-specific fact in this set is sourced exclusively from `era5-uttarakhand/`. Nothing was
imported from the Rajasthan, Tamil Nadu or Assam documentation — those were consulted only for
format and level of detail.

---

## What was consolidated

The set was first drafted as 22 files following the Assam/Tamil Nadu layout, then consolidated into
the Rajasthan phase-audit layout. Seven standalone concept files were merged into the phase audits
where their content is used, and their originals deleted.

### Temporal Processing (formerly `10_TEMPORAL_PROCESSING.md`)

**Merged into:** `03_PHASE_1_AUDIT.md` -> "Temporal Processing Justification (Dates, Times,
Sunrise/Sunset)", with the merge-step portion in `04_PHASE_2_AUDIT.md` -> A.5.

Content merged:
- Study period (2016–2025, 3,653 days) and the 493,155-row arithmetic
- UTC as the sole time reference, and the single IST conversion in `04` step 6
- Sunrise/noon/sunset via pvlib SPA with `method="spa"` pinned — and the altitude-0 m vs
  altitude-1200 m inconsistency between `00b` and `02`
- Cross-midnight UTC handling and the `circular_hour_window()` algorithm that solves it
- De-accumulation predecessor logic and the documented 2016-01-01 edge case
- Nearest-in-time matching (3-hour rejection window) and the unrecorded matched-timestamp gap
- Sun-event-aligned vs fixed-clock-hour sampling, and why every lag/rolling/delta feature is
  therefore defined over *occurrences*
- The `monsoon_index` JJAS vs `SEASON_MAP` JJA inconsistency (flagged, unreconciled)
- The `03_plots_raw.py` docstring's wrong regional climatology

### Spatial Processing (formerly `11_SPATIAL_PROCESSING.md`)

**Merged into:** `03_PHASE_1_AUDIT.md` -> "Spatial Processing Justification".

Content merged:
- ERA5 grid alignment (0.25° anchored to ERA5's own origin) — verified against the 45 observed
  point coordinates
- GADM boundary handling and WorldPop aggregation; the 87.5 % coverage rule
- The full observed point set: 45 points, `UKP_0001–UKP_0045`, 10,475,711 population,
  28.875–30.625 °N / 77.875–80.125 °E
- Nearest-neighbour extraction and why no interpolation is used
- **Elevation handling** — the three inconsistent altitude assumptions, and why this is
  Uttarakhand's central spatial limitation
- Population weighting — where it is and is not applied
- Why the approach is appropriate for regime-level recommendation, and the
  population-representative-not-area-representative caveat

### ERA5 Data Pipeline (formerly `09_ERA5_DATA_PIPELINE.md`)

**Merged into:** `04_PHASE_2_AUDIT.md` -> A.3 "ERA5 Accumulated Fields & De-accumulation".

Content merged:
- The `deaccumulate()` implementation and its stated MARS-convention model
- The four independent lines of evidence for the GHI magnitude anomaly (raw event profile,
  cross-source statistics with two clean controls, downstream magnitudes, and the `era5_LW_down`
  fingerprint)
- What can and cannot be concluded from `era5-uttarakhand/` alone
- The exact one-file verification procedure that would settle it

### Solar Geometry (formerly `12_SOLAR_GEOMETRY.md`)

**Merged into:** `04_PHASE_2_AUDIT.md` -> A.6 "Solar Geometry (why it's computed this way)".

Content merged:
- `compute_solar()` and the **unpinned** `get_solarposition()` method (vs `00b`, which pins it)
- Ineichen clear-sky with default Linke turbidity — and the r = 0.9923 / MBE +5.3 W/m² validation
  that makes this the pipeline's strongest positive result
- The 1200 m flat-altitude assumption and the fact it is never written to output
- Night-time handling, division-by-zero protection, and the three-way ambiguity of `CSI = 0`
- `ETR` computed and discarded

### Solar-Derived Variables (formerly `13_SOLAR_DERIVED_VARIABLES.md`)

**Merged into:** `04_PHASE_2_AUDIT.md` -> A.7 "Solar-Derived Variables (construction &
assumptions)".

Content merged:
- GHI construction and observed magnitudes
- DNI's two-branch derivation, the three-name `avg_sdirswrf` matcher and its latent 3600× unit
  hazard, and the explicit statement that the fallback is **not** a decomposition model
- DHI as a closure residual with no independent basis
- CSI construction, and the key finding that the Tier-2 repair insulated the canonical solar block
  while `GHI_mean` remains exposed
- Cloud cover, precipitation and the heavily-flagged `era5_LW_down`
- The full physical-bounds table for solar variables with observed flag counts

### ERA5 vs NASA POWER Validation (formerly `14_ERA5_POWER_VALIDATION.md`)

**Merged into:** `04_PHASE_2_AUDIT.md` -> A.8 "Cross-Source Validation Decision" (originally titled
"— there isn't one"; retitled 2026-09 once `03b_agreement_analysis.py` and its
`bias_decision_uttarakhand.txt` output were confirmed to exist and have been run).

Content merged:
- The full `C_era5_vs_power_stats.csv` table (n = 493,155)
- The three places the source files say a large MBE "gets addressed in 04", and the confirmation
  that nothing in `04` addresses it
- Variable pairs compared, and the absence of any stratification
- Detailed reading of the RHum (+11.4 %) and wind (−1.14 m/s) disagreements
- The which-side-does-each-clustering-column-come-from table, and the two-entry `CANON_MAP` fix

### Quality Control (formerly `15_QUALITY_CONTROL.md`)

**Merged into:** `04_PHASE_2_AUDIT.md` -> **PART B**, the full Phase 2 preprocessing and QC audit.

Content merged:
- The 13-step sequence in full, with the occurrence-not-hours schema note the script leads with
- Physical-bounds table with observed flag counts (`era5_P_atm` 182,899; `era5_LW_down` 0 post-fix, 363,525 pre-fix)
- The Hampel filter and why 10.0 % of `era5_cloud_cover` and 6.9 % of `era5_GHI` were flagged —
  clouds are weather, not errors
- The four-tier hierarchical imputation chain and the `impute_zone` clarification
- Feature engineering, lag/rolling/delta counts (18 + 24 + 3 = 45, matching the verified figure)
- The 4,050-row lag warm-up drop = 45 × 3 × 30 exactly
- Leakage-safe scaling and the step-13 hard gate
- The verified outcome: 489,105 rows, 90 columns, 100 % complete cases
- The cleaned-file distribution table and its three key observations
- `04c`'s six post-cleaning checks

### Climate Signature feature mapping (drafted as `16_CLIMATE_SIGNATURE.md`, never a separate file)

**Written directly into:** `05_PHASE_3_AUDIT.md` -> "Climate Signature Feature-to-PCM-Property
Mapping".

Content:
- Every Tier-1 and Tier-2 index mapped to its physical mechanism and the PCM property it constrains
- Why the two-tier design is necessary — including the demonstrable finding that Tier 2 insulated
  the clustering matrix from the pipeline's largest data defect
- PCA scope and why the solar block is deliberately kept out
- The table of indices that carry a known problem into the clustering matrix

### Research gap / novelty mapping (drafted as `18_RESEARCH_GAP_MAPPING.md`, never a separate file)

**Written directly into:** `00_MASTER_OVERVIEW.md` -> "Research gaps and novelty mapping".

Content:
- N1–N6 vs RG1–RG5 disambiguation
- Phase -> novelty-claim mapping with a delivered/partial/not-delivered verdict per phase
- **UPDATED (2026-09):** the original finding here — "this run does not demonstrate
  regime-differentiated PCM recommendation" — was itself a symptom of a real bug in
  `07b_charging_feasibility.py` (its regime-dependent Tm cap was a mathematical no-op, dividing away
  its own signal). Fixed: in the current K = 4 run the high-elevation Cluster 3 gets a genuinely
  lower `Tm_target` (55.16 °C vs the constant 57 °C) and a different consensus PCM (PureTemp 53). See `00_MASTER_OVERVIEW.md`'s novelty-mapping
  section for the corrected verdict.
- Phase -> broader-project mapping
- What the mapping explicitly does not claim

### Implementation issues and reproducibility (drafted as `20_` and `21_`, never separate files)

**Written directly into:** `12_FINAL_READINESS_REPORT.md`.

Content: the ranked implementation-issues list (1 fixed, 22 open across three priority tiers), the
full reproducibility checklist with PASS/PARTIAL/FAIL per item, the three gaps that matter most,
and 12 recommended fixes ordered by effort-to-impact.

### Plots and verification suite (drafted as `23_` and `24_`, merged)

**Merged into one file:** `11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md`, mirroring
Rajasthan's `11_OBJECTIVE1_PLOTTING_AUDIT_AND_PROMPT.md` slot.

Content: the committed plot inventory, what each of the 13 Objective 1 plots actually shows, the
`passes_all` defect, the `data/plots/objective1/` figure folder (orphaned at the time, now the generator's output folder), the never-run
`comparison_plots_uttarakhand.py`, the four verification scripts, the two preserved generations of
results, an internal-consistency cross-check, and 13 tabulated defects.

---

## Files deleted

- `09_ERA5_DATA_PIPELINE.md` -> `04_PHASE_2_AUDIT.md` A.3
- `10_TEMPORAL_PROCESSING.md` -> `03_PHASE_1_AUDIT.md` + `04_PHASE_2_AUDIT.md` A.5
- `11_SPATIAL_PROCESSING.md` -> `03_PHASE_1_AUDIT.md`
- `12_SOLAR_GEOMETRY.md` -> `04_PHASE_2_AUDIT.md` A.6
- `13_SOLAR_DERIVED_VARIABLES.md` -> `04_PHASE_2_AUDIT.md` A.7
- `14_ERA5_POWER_VALIDATION.md` -> `04_PHASE_2_AUDIT.md` A.8
- `15_QUALITY_CONTROL.md` -> `04_PHASE_2_AUDIT.md` PART B

Four further files planned under the Assam layout (`16_CLIMATE_SIGNATURE`,
`18_RESEARCH_GAP_MAPPING`, `20_IMPLEMENTATION_ISSUES`, `21_REPRODUCIBILITY`) were never created as
standalone files — their content was written directly into the consolidated targets.

---

## Resulting structure — 15 files

```
00_MASTER_OVERVIEW.md      [Pipeline status + architecture + novelty & research-gap mapping]
|
+- Phase audits (with full embedded justifications):
|  +- 03_PHASE_1_AUDIT.md  [+ Spatial & Temporal Processing Justification]
|  +- 04_PHASE_2_AUDIT.md  [Part A: combine, Tier-2 repair, ERA5 de-accumulation, solar geometry,
|  |                         derived solar variables, cross-source validation
|  |                        Part B: the full 13-step quality control + post-clean QA
|  |                        Part C: combined problems  |  Part D: combined status]
|  +- 05_PHASE_3_AUDIT.md  [+ Climate Signature Feature-to-PCM-Property Mapping]
|  +- 06_PHASE_4_AUDIT.md  [Regime clustering]
|  +- 07_PHASE_5_AUDIT.md  [PCM database + feasibility filtering]
|  +- 08_PHASE_6_AUDIT.md  [MCDM ranking engine]
|  +- 09_PHASE_7_AUDIT.md  [Physics-based validation — 10_physics_validation.py implicit Backward Euler grey-box model]
|  +- 10_PHASE_8_AUDIT.md  [Recommendation cards]
|
+- Context & reference:
|  +- 01_PROJECT_CONTEXT.md
|  +- 02_DATA_SOURCES_AND_VARIABLES.md
|  +- 11_OBJECTIVE1_PLOTTING_AND_VERIFICATION_AUDIT.md
|  +- 13_LITERATURE_MAPPING.md
|
+- Post-pipeline:
   +- 12_FINAL_READINESS_REPORT.md   [Implementation issues + reproducibility + final verdict]
   +- CONSOLIDATION_SUMMARY.md       [This file]
```

Down from 22 planned files to 15, matching Rajasthan's structure one-for-one.

---

## Why this consolidation matters

1. **Single source of truth per phase.** Each phase audit contains its own complete methodology
   justification, not scattered across five concept files.
2. **Reduced cognitive load.** A reader does not need to cross-reference multiple files to
   understand why a method was chosen.
3. **Preserved context.** Justifications are framed where the method is applied — the
   de-accumulation analysis sits next to the merge that performs it, and the quality-control audit
   sits next to the preprocessing it evaluates.
4. **Easier maintenance.** A methodology change updates one place.

---

## Evidence basis — a note specific to Uttarakhand

`era5-uttarakhand/.gitignore` excludes `data/raw/`, `data/processed/` and `data/preprocessed/`.
**None of the pipeline's result CSVs are committed** — not `qc_report.txt`, not `pca_loadings.csv`,
not `bic_selection_uttarakhand.csv`, not `cluster_profiles_uttarakhand.csv`, not
`mcdm_topk_by_cluster.csv`, not `recommendation_cards.md`.

Every observed number in this documentation set was therefore recovered from the **committed plot
tree**, by one of four methods:

| Method | Example |
|---|---|
| Parsing a committed CSV | `C_era5_vs_power_stats.csv` (cross-source statistics); `C_qc_flag_counts.csv` (QC counts) |
| Decoding embedded Plotly base64 payloads | Top-3 PCM ranks and properties from `13_recommended_pcm_summary_interactive.html` |
| Parsing Folium popup HTML | 45 point IDs, coordinates, populations and cluster assignments |
| Reading a rendered summary panel | 493,155 -> 489,105 rows; silhouette 0.362 for the current K = 4 run (earlier K = 5 captures: 0.279, 0.234), see `06_PHASE_4_AUDIT.md`; pooled TOPSIS-vs-GRA Spearman −0.930 (superseded two-method-era figure; current 4-method Kendall's W is 0.782-0.842 per cluster, see `08_PHASE_6_AUDIT.md`) |
| Reproducing a computation against a committed source CSV | The feasibility survivor counts (29/29/29/30 per cluster in the K = 4 run), from the committed PCM database |

Values recovered from a rendered chart rather than parsed from a file are marked **approximate** at
the point of use. Values that could not be recovered are marked **"not available in the source
files"** — principally per-point `L_required` and the VIF report. **Three items originally in this
list are no longer missing**: the BIC/silhouette/DB/CH selection table (read locally and reproduced
in `06_PHASE_4_AUDIT.md`, 2026-10); Kendall's W per cluster, verified directly from
`08_mcdm_ranking.py`'s current output (0.796/0.796/0.782/0.842 for Clusters 0-3, see
`08_PHASE_6_AUDIT.md`); and the PCA component count was recovered (2
components, PC1 90.7%/PC2 6.8% of variance, see `05_PHASE_3_AUDIT.md`).

**The single highest-value fix for this documentation set** is to commit the roughly ten small
result CSVs, or add a `.gitignore` exception for them. See `12_FINAL_READINESS_REPORT.md`.

---

## Consolidation status

**COMPLETE.** All seven standalone concept files have been merged into their phase audits and
deleted; the four never-created files were written directly into their targets. All cross-references
have been updated to point at the consolidated locations.


---

