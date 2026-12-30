# 11 — Plot Guide: Tamil Nadu Pipeline

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

This guide documents what the plotting scripts show, what each result can be used to infer, and where the generated files are written. Paths are relative to the `era5-tamilnadu/` pipeline folder (run scripts from there; `config.py` anchors all output paths). The plots are diagnostic or explanatory unless stated otherwise; a plot does not by itself prove causality or model accuracy.

## How To Run

Run scripts from the `era5-tamilnadu/` folder. Output folders are created automatically.

```text
python 03_plots_raw.py
python 03b_interactive_raw_qa.py
python 04_preprocess_tamilnadu.py
python 04c_postprocess_plots.py
python 04c_interactive_postprocess_qc.py
python 04b_climate_signature.py
# 04d_signature_interactive.py no longer exists; 04b writes the signature HTML plots
python 05_cluster_tamilnadu.py
python 05b_cluster_interactive.py
python 05d_plots_comprehensive.py
python plots/generate_tamilnadu_plots.py
python plots/comparison_plots_tamilnadu.py
python plots/verify_01_preprocessing_tamilnadu.py
python plots/verify_02_clustering_tamilnadu.py
python plots/verify_03_feasibility_tamilnadu.py
python plots/verify_04_ranking_tamilnadu.py
```

`05c_explore_interactive.py` and the four apps under `plots_tamilnadu_ppt/interactive_plots/` are Streamlit apps — launch them with `streamlit run <script>`, not `python`. There is no `Objective 1/` folder; all pipeline scripts live directly in `era5-tamilnadu/` (with the batch plot helpers under `era5-tamilnadu/plots/`). The tables below document the scripts used by the current pipeline.

---

## 1. Raw Data QA: `03_plots_raw.py`

Location: `data/plots/raw/`

| File | What it shows | What it helps infer |
|---|---|---|
| `A_point_map.png` | The 133 population-weighted sample points, sized and colored by population. | Whether the spatial sample covers populated Tamil Nadu and whether high-population cells dominate the sample as intended. |
| `B_event_profile.png` | Mean GHI and ambient temperature at sunrise, solar noon, and sunset. | A timezone/event-order error is suspected if GHI does not peak around noon. |
| `C_era5_vs_power.png` | ERA5 versus NASA POWER scatter plots for GHI, clear-sky GHI, temperature, humidity, and wind. | Agreement, systematic bias, scatter, and outliers between the two sources. The 1:1 line is a visual reference, not a calibration result. |
| `C_era5_vs_power_stats.csv` | MBE, RMSE, correlation, and sample count for each comparison variable. | The numerical evidence used to decide whether ERA5 can remain the backbone or needs quantile mapping. |
| `D_missing_heatmap.png` | Missing percentage by point and variable. | Whether gaps are localized to particular points or variables, and whether missingness is larger than expected before cleaning. |
| `E_seasonal_boxplots.png` | Noon GHI and ambient-temperature distributions by Winter, Summer, Monsoon, and Retreat seasons. | Seasonal spread, outliers, and whether the broad Tamil Nadu hot/monsoon pattern is plausible. |
| `F_yearly_trend.png` | Mean noon GHI and ambient temperature for each year from 2016 to 2025. | Abrupt year-to-year steps that could indicate a download, unit, or processing discontinuity. |

Interactive equivalents are written by `03b_interactive_raw_qa.py` to `data/plots/raw_interactive/` with the same A-F names and `.html` extensions. `03b_agreement_analysis.py` additionally writes `data/processed/era5_power_agreement_tamilnadu.csv`, `data/plots/qc/qc_era5_power_scatter.html`, and `outputs/bias_decision_tamilnadu.txt`.

---

## 2. Preprocessing QA: `04_preprocess_tamilnadu.py` and `04c_postprocess_plots.py`

The first script writes diagnostics to `data/preprocessed/`:

| File | What it shows | What it helps infer |
|---|---|---|
| `savitzky_golay_diagnostic.png` | The smoothing diagnostic used during preprocessing. | Whether smoothing preserves the shape of the radiation signal rather than flattening peaks. |
| `correlation_heatmaps.png` | Correlation structure of the climate variables before/around feature engineering. | Whether expected relationships, such as temperature-humidity opposition, are present and whether a variable is suspiciously disconnected. |

`04c_postprocess_plots.py` writes to `data/plots/post_preprocess/`:

| File | What it shows | What it helps infer |
|---|---|---|
| `A_missing_post.png` | Residual missingness after physical filtering and imputation. | Whether the cleaned file is ready for signature construction; non-zero blocks require investigation. |
| `B_distributions_post.png` | Histograms of cleaned physical variables. | Whether cleaning introduced implausible spikes or collapsed a distribution around an imputed value. |
| `C_qc_flag_counts.png` | Counts flagged by physical bounds and Hampel filtering. | Which variables drove quality-control changes and whether one variable dominates the exclusions. |
| `C_qc_flag_counts.csv` | The numeric version of the QC counts. | Reproducible reporting of the plot values. |
| `D_lag_sanity.png` | Noon GHI against the seven-day lagged value. | Positive but imperfect structure supports temporal continuity; a near-zero or broken pattern suggests lag construction trouble. |
| `E_point_timeseries.png` | One cleaned point-year with raw-looking GHI and rolling means. | Whether the annual seasonal shape survives cleaning and whether smoothing is overly aggressive. |
| `F_correlation_post.png` | Correlations among cleaned and engineered daytime variables. | How feature engineering changes relationships used by the climate signature and clustering stages. |

Interactive postprocessing equivalents are in `data/plots/post_preprocess_interactive/` as HTML files.

---

## 3. Climate Signature: `04b_climate_signature.py`

Location: `data/processed/signatures/`

| File | What it shows | What it helps infer |
|---|---|---|
| `signature_correlation_heatmap.png` | Correlations among the canonical climate-signature indices. | Redundant or strongly related climate descriptors and whether PCA/standardization is warranted. |
| `signature_distributions.png` | Distributions of signature variables such as temperature, GHI, cloudiness, and humidity indices. | Skew, outliers, and the range of climate conditions passed into regime discovery. |
| `point_signature_map.png` | Spatial maps of mean GHI and monsoon-related signature indices. | Geographic gradients in solar resource and monsoon behavior that may explain different climate regimes. |

Interactive equivalents are written directly by `04b_climate_signature.py` to `data/plots/signatures/`: `signature_correlation_heatmap.html`, `signature_distributions.html`, `signature_point_map.html`. (The old `data/plots/signatures/interactive/{A_signature_layers,B_correlation,C_distributions,D_scatter_matrix}.html` path was dead output from `04d_signature_interactive.py`, deleted 2026-09-08 — `04b` never wrote there itself; that stale directory was removed 2026-09-16.)

The signature stage also derives `Tm_target` and `L_required`. Current sizing uses a 300 L/day draw and `SHARE_PCM=0.5`; the generated `L_required` values are run-specific and should be read from the signature or feasibility CSV rather than inferred from a plot.

---

## 4. Climate Regimes: `05_cluster_tamilnadu.py`

Location: `data/processed/clustering/`

| File | What it shows | What it helps infer |
|---|---|---|
| `cluster_map.png` | GMM cluster labels mapped to the population-weighted points. | The geographic arrangement and spatial continuity of the climate regimes used for PCM recommendations. | 

The non-plot files `bic_selection_tamilnadu.csv` and `kmeans_comparison_tamilnadu.csv` support the choice of `K=3`; they are evidence for model selection, not visualizations.

Interactive cluster outputs from `05b_cluster_interactive.py` are in `data/plots/clustering/interactive/`:

| File | What it shows | What it helps infer |
|---|---|---|
| `A_cluster_map.html` | Hard labels and soft GMM membership probabilities. | Boundary uncertainty and points that do not belong strongly to one regime. |
| `B_cluster_profiles.html` | Population-weighted climate properties by cluster. | The physical climate differences behind each cluster label. |
| `C_population_share.html` | Population share assigned to each cluster. | The demand relevance of each regime, not just its geographic area. |
| `D_k_selection.html` | BIC and silhouette values over candidate cluster counts. | Whether K=3 is supported by the selected model diagnostics. |

`05c_explore_interactive.py` is a Streamlit explorer rather than a batch plot generator. It displays raw/processed time series and a property-colored map and caches the map as `data/plots/interactive_explorer/location_map.html`.

---

## 5. Comprehensive Climate Plots: `05d_plots_comprehensive.py`

Location: `data/plots/comprehensive/`. By default this script reads the processed climate file; set `USE_PROCESSED=False` in the script for raw-file plots.

### Maps

| File | Meaning |
|---|---|
| `maps/A0_all_points_overview.html` | All sampled points, with population and summary values available on hover. |
| `maps/A1_GHI_mean_map.html` | Spatial pattern of mean noon GHI, with a heatmap overlay. |
| `maps/A2_population_map.html` | Population weighting represented spatially. |
| `maps/A3_india_context.html` | Tamil Nadu points shown in national geographic context. |

These maps show spatial coverage and gradients. They do not establish that climate causes a PCM ranking difference without downstream target and ranking evidence.

### Time Series and Statistics

| File | What it shows | Main Inference |
|---|---|---|
| `timeseries/B1_noon_GHI_sample_points.png` | Seven-day rolling noon GHI for 12 sample points. | Compare seasonal timing and variability among representative locations. |
| `timeseries/B2_noon_GHI_all_points.png` | All point traces plus the Tamil Nadu mean. | Distinguish statewide behavior from local variability. |
| `timeseries/B3_Tamb_vs_GHI_scatter.png` | Ambient temperature versus GHI. | Inspect whether hotter conditions tend to coincide with stronger/weaker radiation in sampled data. |
| `timeseries/B4_annual_cycle_GHI.png` | Annual cycle of noon GHI. | Identify seasonal solar-resource pattern. |
| `statistics/C1_correlation_matrix.png` | Correlations among selected climate variables. | Identify covariate redundancy and unexpected relationships. |
| `statistics/C2_GHI_violin_season.png` | Seasonal GHI distributions. | Compare medians and spread between seasons. |
| `statistics/C3_diurnal_profile_season.png` | Sunrise/noon/sunset profiles by season. | Check event timing and seasonal diurnal differences using the three sampled events. |
| `statistics/C4_cloud_vs_GHI_density.png` | Cloud-related variable versus GHI density/relationship. | Inspect how cloudiness is associated with radiation availability. |
| `solar_resource/D1_CSI_distribution.png` | Clear-sky index distribution. | Describe cloud attenuation and radiation intermittency. |
| `solar_resource/D2_top20_points_GHI.png` | Highest-noon-GHI points. | Locate strongest sampled solar-resource points; not a population-weighted ranking unless population is encoded. |

---

## 6. Objective 1 PCM Plots: `plots/generate_tamilnadu_plots.py`

Location: `data/plots/objective1/`. Each numbered plot has a static PNG where implemented and usually an interactive HTML counterpart.

| Plot | What it shows | What it helps infer |
|---|---|---|
| `01_raw_vs_preprocessed_radiation` | Raw and cleaned GHI for one point. | Whether preprocessing changed the radiation series materially. |
| `02_climate_regime_map` | GMM cluster labels geographically. | Where each climate regime occurs and how confidently points are assigned. |
| `03_melting_point_vs_latent_heat` | Feasibility records in Tm-latent-heat space, with cluster windows/floors. | Which candidates satisfy temperature and latent-heat constraints for each cluster. |
| `04_feasible_candidates_highlighted` | All PCM database records versus feasibility records. | How hard screening reduces the candidate set relative to the full 62-record database. |
| `05_pcm_survivors_per_cluster` | Count of feasibility-audit rows by cluster. | Use only `passes_all=True` rows for survivor counts; the CSV itself retains all audited candidates. |
| `06_pcm_feasibility_scatter_and_survivors` | Combined scatter and count summary. | Compact view of candidate properties and cluster-level filtering. |
| `07_bump_chart_ranks` | Rank of leading PCMs across TOPSIS, GRA, PROMETHEE, VIKOR, and consensus. | Agreement or rank reversal between decision methods. |
| `08_method_rank_correlation_heatmap` | Spearman and Kendall correlations among method ranks. | Whether methods produce broadly consistent orderings. |
| `09_monte_carlo_top3_probability` | Top-3 inclusion probability from Monte Carlo uncertainty draws (N_DRAWS=5000, raised 2026-09-16 for the final reported run). | Ranking stability under perturbed weights and PCM properties. `08_mcdm_ranking.py` also writes `data/plots/qc/qc_montecarlo_inclusion.html` directly. |
| `10_rank_reversal_violin_bar` | Rank distributions and rank spread across methods. | Which candidates are sensitive to the MCDM method. |
| `11_agreement_plot` | Simulated performance rank versus consensus rank. | Whether higher MCDM rank tends to correspond to better simulated performance. |
| `12_tank_temperature_melt_fraction` | Synthetic daily tank temperature and melt-fraction profile. | Illustrates intended charging/melting/discharging phases (explanatory profile). |
| `13_recommended_pcm_summary` | Top-3 consensus recommendations and properties per cluster. | Communicates final candidate shortlist; check stability and physics evidence alongside it. |

---

## 7. Cross-Step PCM Comparisons: `plots/comparison_plots_tamilnadu.py`

Location: `data/plots/comparison/`

| File | What it shows | What it helps infer |
|---|---|---|
| `01_comparison_cluster_ghi.png` | Mean GHI and standard deviation by cluster. | Whether regimes differ in solar resource. |
| `02_comparison_temp_vs_tm_target.png` | Cluster mean temperature versus PCM target melting point. | Whether target has a consistent offset from climate temperature. |
| `03_comparison_mcdm_methods.png` | Top-five ranks from each MCDM method, side by side. | Method agreement and disagreements in candidate rankings. |
| `04_comparison_mc_vs_rank.png` | Consensus rank versus Monte Carlo Top-3 probability. | Whether nominal rank is supported by uncertainty stability. |
| `05_comparison_latent_heat_distribution.png` | Latent-heat distributions for database records and feasibility rows. | How screening changes material-property distribution. |
| `06_comparison_physics_vs_rank.png` | Consensus rank against simulated hours target met and complete cycles/year. | Whether decision rankings align with physical performance and cycling. |
| `07_comparison_cross_cluster_top_pcm.png` | Properties of each cluster's consensus rank-1 PCM. | Whether recommended material properties change across regimes. |
| `08_comparison_rank_sensitivity.png` | Rank response to selected weight shifts. | How sensitive the result is to weighting assumptions. |

---

## 8. Step-by-Step Verification: `plots/verify_01…04_*.py`

Standalone verification scripts run manually after each stage. They re-read stage inputs/outputs and emit PNG figures.

| Script | Run after | Reads | Output Dir | Key Plots |
|---|---|---|---|---|
| `verify_01_preprocessing_tamilnadu.py` | `04_preprocess_tamilnadu.py` | `climate_tamilnadu_points.csv`, `tamilnadu_cleaned_physical.csv` | `data/plots/verify_preprocessing/` | Distributions, data completeness (>95% target), statistical summary, correlation, pass/fail card |
| `verify_02_clustering_tamilnadu.py` | `05_cluster_tamilnadu.py` | `climate_signature_tamilnadu.csv`, `cluster_assignments_tamilnadu.csv` | `data/plots/verify_clustering/` | Elbow curves (silhouette/BIC/DB/CH), PCA projection, geographic map, cluster profiles |
| `verify_03_feasibility_tamilnadu.py` | `07_feasibility_filter.py` | `pcm_database_tamilnadu.csv`, `feasibility_survivors_by_cluster.csv` | `data/plots/verify_feasibility/` | Survival rate per cluster, feasible Tm–L property space, constraint pass/fail |
| `verify_04_ranking_tamilnadu.py` | `08_mcdm_ranking.py` | `mcdm_topk_by_cluster.csv`, `mcdm_full_rankings.csv` (renamed 2026-09-08 from `mcdm_full_scores_by_cluster.csv`), `mcdm_method_agreement.csv` | `data/plots/verify_ranking/` | Method correlation heatmap, Top-3 inclusion probability, rank distributions |

---

## Reading Rules

1. **Plot + CSV Pair**: Always use the plot and its source CSV together.
2. **Filter Audit**: `feasibility_survivors_by_cluster.csv` is a full audit; count actual survivors using `passes_all=True`.
3. **Database Scope**: 62 candidate records (55 manufacturer-derived + 7 literature).
4. **Run-Specific Outputs**: Treat targets, probabilities, Spearman values, and solar fractions as run-specific outputs.
5. **Validation Primacy**: Plots do not replace numerical tests, Monte Carlo analysis, or physics validation tables.
