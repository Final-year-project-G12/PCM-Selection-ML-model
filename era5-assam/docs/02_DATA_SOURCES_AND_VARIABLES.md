# 02 — Data Sources and Variables

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

| Source | Product | Coverage | Used for |
|---|---|---|---|
| ERA5 (Copernicus CDS) | Hourly single levels, 0.25°; sampled at 3 sun events per day (sunrise, solar noon, sunset) | 80 points, 2016-01-01 to 2025-12-31, 876,720 rows (80 × 3,652 days × 3) | Tier-1 signature (temperature, humidity, wind, GHI, clear-sky index at sun events) |
| NASA POWER | Hourly point API: `ALLSKY_SFC_SW_DWN, CLRSKY_SFC_SW_DWN, T2M, RH2M, WS10M` | All 80 points, daily aggregates 2016–2025 (292,160 point-days); full hourly series kept for the 4 medoids | Tier-2 true-daily indices; ERA5 bias correction; physics weather |
| WorldPop 2020 | 100 m population, aggregated to the 0.25° grid | 80 highest-density cells, 30.75 M people | Population-weighted sampling and profile weighting |
| ERA5 geopotential | Surface elevation | −12 to 993 m | Elevation (PCA block) |
| PCM database | 55 manufacturer + 7 literature rows (`PCM_data/`, MICE + PMM imputed) | 62 candidates | Phases 5–7 |

**Data flow in this folder**
- `data/raw/` holds all raw downloads.
- `data/processed/population_grid_points.csv` is the verified 80-point grid (the fixed input).
- `00b_build_suntimes.py` → `suntimes.csv`.
- `02b_build_daily_aggregates_assam.py` → `daily_aggregates_assam_src.csv` (IST daily NASA POWER table).
- `02_combine_assam.py` → `climate_assam_points.csv` (hour-aligned ERA5 + NASA POWER sun-event table, 876,720 rows).
- All are regenerated from `data/raw` by `run_all_assam_v2.py`.
- `data/raw/`: ERA5 sun-event NetCDF (240 files), NASA POWER hourly JSON for all 80 points 2016–2025 (+ 2011–2015 for 3 points), WorldPop raster, GADM boundary. Raw downloads are kept, never regenerated.

**Grid:** latitude 24.38–27.63 N, longitude 89.88–95.63 E.

**ERA5 variables in the sun-event table:**
- `T_amb`, `T_dew`, `RHum`, `W_spd`, `W_dir`
- `GHI`, `DNI`, `DHI`, `LW_down`
- `cloud_cover`, `precipitation`, `P_atm`
- `SZA`, solar azimuth
- `GHI_clearsky` (ERA5 `ssrdc` for all rows), `CSI`

Matching NASA POWER columns are attached per event.

**Seasons:** Assam IMD seasons, as labelled by `02_combine_assam.py`:
- Winter: Dec–Feb
- Pre-Monsoon: Mar–May
- Monsoon: Jun–Sep
- Post-Monsoon: Oct–Nov

**Known gaps**
- No NASA POWER precipitation (`PRECTOTCORR`) was downloaded, so `monsoon_index` is a GHI-fraction proxy (Jun–Sep GHI / annual GHI).
- The Köppen–Geiger raster is not on disk, so external Köppen validation is stubbed.
