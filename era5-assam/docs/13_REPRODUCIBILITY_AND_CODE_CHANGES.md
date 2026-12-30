# 13 — Reproducibility and Code Changes

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Run
- **Interpreter:** `C:\Python314\python` (pandas 2.3.3, scikit-learn 1.9.0).
- **Full pipeline:** `python run_all_assam_v2.py`. It runs every stage from `data/raw` and stops at the first failure: `00b` sun times, `02b` daily table, `02_combine`, then Phases 2–8. The 20 figure scripts follow. Per-stage logs are in `outputs/plotlogs/`.
- **Runtime:** about 45 minutes (`02_combine` about 13, MCDM Monte Carlo about 11, figures about 4).
- **Not run by it:**
  - `00a` (the verified 80-point grid is the fixed input `data/processed/population_grid_points.csv`);
  - `00c` and the download scripts `00_unzip`, `01`, `01b`, `01c`, `01d` (raw files are already in `data/raw`).
- **Verified:** a full run inside this folder reproduces the development copy's results file for file. `00b`, `02b` and the original `02_combine` reproduce the stored files exactly.

## Provenance of every script
| Script | Origin | Changes |
|---|---|---|
| `04_preprocess_assam.py`, `04b_climate_signature_assam.py`, `05_cluster_assam.py`, `05a_level_b_regime_shift_assam.py`, `cluster_lib.py`, `signature_lib.py` | Rajasthan (`PCM-Selection-ML-model/era5-rajasthan`) | file names "rajasthan" → "assam"; season lists → Assam IMD seasons |
| `07`, `08`, `08_phase8`, `09`, `10`, `11`, `physics_lib.py`, `provenance_lib.py`, `01b`, `01c`, `01d`, `PCM_data/` | the earlier Assam repository (Assam ports of the Rajasthan engines) | `01c` reads medoids from `cluster_medoids_assam.csv`; `11` mains rule and seasons (below) |
| Root plot scripts (`00d`, `03_plots_raw`, `03b_*`, `04c_*`, `05b`, `05d`) and `PLOTSV2/*` | Rajasthan (`phase1_data_collection` from the `PCM-Selection-ML-model-TN-latest` copy) | names; fixes below |
| `config.py` | Assam repo | plus reference-script names, `PCA_N_COMPONENTS = 4`, plots under `data/plots/` |
| New: `00_adapt_daily_to_rajasthan_format.py`, `06_prepare_phase4_inputs_assam.py`, `07b_feasibility_mains_sensitivity.py`, `PLOTSV2/plot12_tank_simulated_assam.py`, `run_all_assam_v2.py` | written for this pipeline | — |

## Fixes to ported code (each marked `O1-v2` in the source)
0. **`02_combine_assam.py` hour alignment:** nearest-hour matching → interval containing the event (ERA5 accumulated at ceil(t), POWER at floor(t), instantaneous at the nearest hour, SZA at the interval midpoint). Evidence and effect: [03](03_PHASE_1_DATA_COLLECTION.md). It is now the first stage of `run_all_assam_v2.py` (about 10 minutes).
1. **Season names** (`signature_lib`, `04_preprocess`, `11`, `03b_agreement`, `03b_interactive`, `03_plots_raw`, `05d`, `phase1`): Winter / Summer / Monsoon / Retreat → Winter / Pre-Monsoon / Monsoon / Post-Monsoon (Assam IMD months). Before the fix, GHI quantile mapping skipped Pre- and Post-Monsoon, and Level B and the seasonal analysis saw only 2 seasons.
2. **`11_seasonal_pcm_sensitivity.py`:** T_mains = Ta − 2 → max(5, Ta − 6), the Assam basis used for the annual L_required.
3. **`06_prepare_phase4_inputs_assam.py`:** applies the Assam L_required basis to the reference profile and keeps the reference value as an audit column.
4. **`generate_assam_plots.py`:**
   - map extent was hardcoded to Rajasthan, which left the map empty; now taken from the grid;
   - `cm.get_cmap` → `plt.get_cmap` (Matplotlib API);
   - plot-13 title spacing;
   - plot 12 removed and replaced by the simulation-based `plot12_tank_simulated_assam.py` (the original was an illustrative sine schematic with a Rajasthan ambient of 28 ± 14 °C, and it labelled the charging ceiling "PCM Tm").
5. **`verify_02_clustering_assam.py`:** it refit a full-covariance GMM on raw features. It now uses the exact `*_z` clustering matrix, and its K curves are read from `bic_selection_assam.csv`.
6. **`09_mcdm_vs_physics_agreement.py`:** 3-colour list → 6 colours (K=4); axis labelled "Borda-score rank (higher = better)".
7. **`comparison_plots_assam.py`:** a duplicate property merge created `Tm_C_x` / `Tm_C_y` and silently skipped comparison 07. The PCM database path now points to `PCM_data/` inside the folder.
8. **`comparison_phase5_lrequired_before_after.py`:**
   - it counted evaluated rows (248 vs 248) instead of `survives_all`;
   - Rajasthan audit baselines and labels were replaced by the Assam mains-rule comparison;
   - the "before" file is produced by `07b_feasibility_mains_sensitivity.py` (runs `07` on the Ta − 2 profile in a temporary folder).
9. **`00d_population_grid_viz.py`:** `Scattermapbox` → `Scattermap` (Plotly API).
10. **`build_plots_folder_assam.py`:** reads sources from `data/plots/`; adds the cluster-3 bump chart; also writes `data/plots/ppt/`.
11. **`verify_03`, `generate`, `comparison`:** PCM database path `../PCM_data` → `PCM_data`.
