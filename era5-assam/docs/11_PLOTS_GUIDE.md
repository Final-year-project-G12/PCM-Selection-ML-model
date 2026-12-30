# 11 — Plots Guide

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

All Rajasthan figure sets are reproduced for Assam: 159 figure files (PNG / HTML) plus the curated 29-figure presentation set. Regenerate everything with `python run_all_assam_v2.py plots` (20 scripts). Layout follows Rajasthan's `data/plots/`.

| Folder | n | Content | Script |
|---|---|---|---|
| `data/plots/phase1_data_collection/` | 6 + csv | A point map, B event profile, C ERA5-vs-POWER scatter + stats, D missing heatmap, E seasonal boxplots, F yearly trend | `PLOTSV2/phase1_data_collection_assam.py` |
| `data/plots/raw/`, `raw_interactive/` | 6 + 6 | raw-data QA (same panels, PNG / HTML) | `03_plots_raw.py`, `03b_interactive_raw_qa.py` |
| `data/plots/qc/` | 6 | population grid, ERA5–POWER scatter, calibration check, Monte-Carlo inclusion, seasonal flip heatmap, Level-B Sankey | `00d`, `03b_agreement`, `10`, `08`, `11`, `05a` |
| `data/plots/preprocess/` | 2 | correlation heatmaps, Savitzky–Golay diagnostic | `04_preprocess_assam.py` |
| `data/plots/post_preprocess/`, `post_preprocess_interactive/` | 6 + 5 | missingness, distributions, QC flag counts, lag sanity, point time series, correlation | `04c_postprocess_plots.py`, `04c_interactive_postprocess_qc.py` |
| `data/plots/verify_preprocessing/` | 7 | distributions, completeness, statistics, feature engineering, correlation, quality metrics, summary | `PLOTSV2/verify_01_preprocessing_assam.py` |
| `data/plots/signatures/` | 6 | signature distributions, correlation heatmap, point signature map (PNG + HTML) | `04b`, `PLOTSV2/phase3_climate_signature_assam.py` |
| `data/plots/verify_clustering/` | 6 | K diagnostics (read from `bic_selection_assam.csv`), silhouette, PCA projection, geographic map, cluster profiles, sizes | `PLOTSV2/verify_02_clustering_assam.py` |
| `data/plots/clustering/interactive/` | 4 | cluster map, profiles, population share, K selection | `05b_cluster_interactive.py` |
| `outputs/qc_*.html` | 4 | cluster map (size = population), K-selection curve with bootstrap ARI, profile bars, population share | `05_cluster_assam.py` |
| `data/plots/comprehensive/` | 14 | maps (A0–A3), time series (B1–B4), statistics (C1–C4), solar resource (D1–D2) | `05d_plots_comprehensive.py` |
| `data/plots/objective1/` | 34 | the 13 Objective-1 figures with interactive versions; bump charts for **all 4 clusters**; `11b_physics_vs_mcdm_all_clusters.html`; **12 is simulation output** | `PLOTSV2/generate_assam_plots.py`, `plot12_tank_simulated_assam.py`, `09_mcdm_vs_physics_agreement.py` |
| `PLOTSV2/verify_feasibility/` | 6 | survival rate, feasible property space, top candidates, constraint analysis, property distributions, summary | `verify_03` |
| `PLOTSV2/verify_ranking/` | 6 | method correlation, Top-3 probability, rank distributions, rank reversal, method agreement, summary | `verify_04` |
| `data/plots/comparison/` | 8 + 2 | cross-step comparisons 01–08; Tm-cap p05-day vs worst-month; L_required mains rule (Ta − 2 vs Assam) | `comparison_plots_assam.py`, `comparison_phase3_*`, `comparison_phase5_*` |
| `PLOTSV2/Plots/` and `data/plots/ppt/` | 29 + 29 | curated presentation set in 6 phase folders (1 Data collection … 6 PCM Recommendation and Output) | `PLOTSV2/build_plots_folder_assam.py` |

## Notes for readers
- Cluster numbers are latitude-ordered: 0 is south, 3 is Upper Assam. Colours are not identical across scripts, so read the legends.
- `comparison/02` uses unweighted cluster means; the profile tables are population-weighted.
- **Figures corrected compared with the Rajasthan scripts** (see [13](13_REPRODUCIBILITY_AND_CODE_CHANGES.md)):
  - regime-map extent;
  - K-diagnostic curves;
  - plot 12;
  - comparison 07;
  - the L_required before/after count;
  - plot-13 title spacing;
  - the agreement-plot colour list and axis label.
- Not reproducible from data: Uttarakhand's hand-drawn "Clustering.jpeg" concept diagram has no source script in any state.
