# 00 — Master Overview: ERA5 Uttarakhand Climate → PCM Selection Pipeline

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Uttarakhand current results](../../docs/uttarakhand/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline. Uttarakhand's features and regimes were also rebuilt.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
> - The "AHP" priors are fixed weights set by the project. No pairwise matrix was elicited and no consistency ratio exists, so the scheme is not AHP.
<!-- /o1-review -->

> **Note (2026-12-24):** the Avargani et al. (2021) "300 L at 60 °C" figure is a CFD result with water flowing from the collector during operation, not a tested overnight discharge. See `docs/IMPROVEMENTS_2026-12-24.md`.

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
