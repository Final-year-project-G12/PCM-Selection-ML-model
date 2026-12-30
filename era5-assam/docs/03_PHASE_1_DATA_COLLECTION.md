# 03 — Phase 1: Data Collection, Sun-Event Table and Cross-Source Agreement

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Steps and their verification status (2026-11-28)
| Step | Script | Status |
|---|---|---|
| 80-point population-weighted grid | `00a_build_population_grid.py` | Correct (user-confirmed). `population_grid_points.csv` is byte-identical in every copy. |
| Sun times (sunrise / noon / sunset, UTC, pvlib SPA) | `00b_build_suntimes.py` | Correct. Rebuilt from scratch, identical to the stored table (0 s difference); 876,720 events. |
| Elevation (ERA5 geopotential) | `00c_attach_elevation.py` | Same logic as Rajasthan |
| ERA5 download (sun-event hour windows; instant + accumulated incl. `ssrdc`) | `00_unzip_accum.py`, `01_download_era5_assam.py` | Same logic as Rajasthan; 240 NetCDF files cover 24.0–28.25 N, 89.5–96.25 E |
| NASA POWER download (hourly, `time-standard = UTC`) | `01b_download_nasapower.py` | 80 points × 10 years, coordinates match the grid exactly |
| ERA5 + NASA POWER → sun-event table | `02_combine_assam.py` | **Hour-matching error found and fixed** (below) |
| NASA POWER daily table (IST days) | `02b_build_daily_aggregates_assam.py` | Correct. Rebuilt from raw, identical (292,160 point-days) |

## The hour-matching fix in `02_combine_assam.py`
The original script (Rajasthan's design) took the **nearest hour** of each source for every variable. The raw files show the two sources label their hours differently:
- **ERA5 accumulated fields** (ssrd, ssrdc, strd, tp) stamped T cover the hour *ending* at T. The clear-sky `ssrdc` peaks **+0.52 h** after solar noon by label (24/24 samples, range 0.49–0.58 h).
- **NASA POWER hourly values** stamped T cover the hour *starting* at T. The clear-sky diurnal centre is **0.45 h before** solar noon (7 points).

So nearest-hour matching paired ERA5 and POWER radiation that were one hour apart. ERA5 sunrise and sunset radiation could also come from the hour before the event.

**Fix (v2):** every source reads the one-hour interval that contains the event:
- ERA5 accumulated / mean-rate variables at label **ceil(t)**;
- NASA POWER at label **floor(t)**;
- ERA5 instantaneous variables (t2m, d2m, u10, v10, sp, tcc) at the nearest hour, as before;
- `era5_SZA` at the interval midpoint, so the downstream night mask refers to the same hour. The exact event zenith is kept as `era5_SZA_event`.

Three audit columns were added: `era5_SZA_event`, `era5_acc_label_utc`, `power_label_utc`.

| Event | ERA5–POWER GHI r, old → fixed | MBE (W/m²), old → fixed |
|---|---|---|
| Sunrise | 0.81 → **0.93** | −36.6 → **+1.7** |
| Sunset | 0.52 → **0.95** | +43.6 → **+2.1** |
| Noon | 0.65 → 0.67 | −13.7 → −16.4 |

**Effect on Objective 1:** none on the results.
- The 4-regime partition, medoids, feasible sets, MCDM Top-3 (identical scores and Monte-Carlo %) and physics ρ are identical to the pre-fix run.
- Only the solar values inside the signature and the bias-correction statistics changed.

Rajasthan's `02_combine` has the same matching logic and was not modified.

## Rajasthan agreement rule (`03b_agreement_analysis.py`, noon GHI)
- n = 292,240
- MBE −16.4 W/m² (2.7 % of mean)
- **r = 0.674**, below the 0.7 threshold, so the decision is **MANUAL_REVIEW** (`outputs/bias_decision_assam.txt`)
- Structural diagnostics are clean: no near-zero noon GHI, and event timing is correct.

With the hours aligned, sunrise and sunset agree well (r 0.93 / 0.95). The remaining noon disagreement is real instant-to-instant cloud variability between a reanalysis and a satellite product over Assam. It is mitigated by per-season quantile mapping (Phase 2) and by taking all daily solar indices from NASA POWER (Tier 2).

**Figures:** `data/plots/phase1_data_collection/` (A point map, B event profile, C ERA5-vs-POWER scatter + stats, D missing heatmap, E seasonal boxplots, F yearly trend), `raw/`, `raw_interactive/`, `qc/qc_population_grid.html`, `qc/qc_era5_power_scatter.html`.
