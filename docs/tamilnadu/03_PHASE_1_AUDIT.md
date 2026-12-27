# 03 — Phase 1 Audit: Data Collection

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

Scripts: `00a_build_population_grid.py`, `00b_build_suntimes.py`, `00c_attach_elevation.py`, `01_download_era5_tamilnadu.py`, `01b_download_nasapower.py`, `00_unzip_accum.py`.

> **ELEVATION ADDED (2026-09-16).** Tamil Nadu now has its own `00c_attach_elevation.py`,
> matching Rajasthan's. The "flat 150 m proxy" limitation described below is **resolved** —
> see the new subsection 2b. Sections below that still describe the flat-proxy behavior are
> kept as historical context for why the fix mattered, not as the current state.

## Purpose
Determine the coordinates (where) and timestamps (when) to sample climate data, then retrieve ERA5 and NASA POWER historical records for Tamil Nadu with full spatial and temporal rigor.

---

## Inputs
- **GADM Boundary**: Administrative Level 1 boundary file for Tamil Nadu (v4.1 India admin-1).
- **WorldPop Raster**: WorldPop 2020 UN-adjusted 100 m population density raster for India.
- **CDS API Credentials**: Access tokens for ECMWF Copernicus Data Store.
- **NASA POWER API**: Hourly cached satellite and model meteorological dataset.

---

## Processing Details & Methodological Justifications

### 1. Population-Weighted Sampling (`00a_build_population_grid.py`)
- **Grid Alignment**: Aggregates population density onto a 0.25° grid pre-aligned to ERA5's grid origin (`lat=90.0, lon=-180.0`). This guarantees a 1:1 spatial grid mapping between population cells and ERA5 grid nodes, preventing grid cell collapse (where multiple points snap to the same reanalysis cell).
- **87.5% Population Rule**: Sorts grid cells by population density descending and retains the minimal set of cells required to cover **`COVERAGE_TARGET = 0.875` (87.5%)** of Tamil Nadu's total population.
- **Tamil Nadu Spatial Grid**: Yields **133 points** (`TNP_0001` to `TNP_0133`).

### 2. Spatial Processing Justification (formerly `11_SPATIAL_PROCESSING.md`)
- **Why Population-Weighting**: Uniform geometric grids spend computation on sparsely populated forest or mountain zones. Population-weighting ensures that discovered climate regimes represent regions where actual domestic solar water heating demand exists.
- **Nearest-Neighbor Snapping**: Coordinates snap to nearest ERA5 grid centers using Euclidean distance. Pre-aligning grid cells guarantees 1:1 mapping without distortion.
- **Elevation Handling** *(resolved 2026-09-16 — see subsection 2b below)*:
  - Tamil Nadu previously used a **flat default terrain assumption of 150 m** in `02_combine_tamilnadu.py` for atmospheric pressure and clear-sky solar calculations, for every point regardless of real terrain.
  - *Historical justification & limitation*: Flat 150 m was a reasonable proxy for the coastal plains and interior tablelands where >90% of Tamil Nadu's population resides, but ignored high-relief montane zones in the Western Ghats (e.g., Nilgiris / Ooty at ~2,240 m) — a real error for a real fraction of sampled points, unlike comparatively flat Rajasthan. `DEFAULT_ALT_M = 150` in `02_combine_tamilnadu.py` remains as the fallback only for a point where `elevation_m` is somehow missing/NaN — it should never actually fire now that `00c` populates every point.

### 2b. Real Per-Point Elevation (`00c_attach_elevation.py`) — added 2026-09-16
- **What it does**: downloads ERA5's time-invariant surface geopotential field (`z`) over the population grid's bounding envelope — **one CDS request** (geopotential is time-invariant, not a per-year weather field), cached at `data/raw/era5/invariant/era5_TN_geopotential.nc` so it never touches or triggers re-download of the sun-event instant/accum files. Converts `z / 9.80665` (WMO standard gravity) to per-point `elevation_m`, nearest-grid-cell snapped, written into `population_grid_points.csv`.
- **Result** (133 points): range **-0.0 m to 1,283.4 m**, mean **282.4 m**. All values within the plausible Earth-surface sanity band (-420 m .. 8850 m).
- **Known limitation, accepted, not further corrected**: ERA5's native grid is ~0.25° (~28 km), so its orography is a grid-cell MEAN elevation — in areas with sharp relief (the Nilgiris escarpment), a single cell value smooths out real local topography (hence the 1,283 m max here, well below Ooty's true ~2,240 m). Still far closer to the truth than one flat number for the whole state.
- **Downstream effect**: `02_combine_tamilnadu.py` already had the code path to read `elevation_m` per point for `pvlib` solar geometry / clear-sky irradiance (it just had no real data to read before) — no changes needed there. Every phase from Phase 2 (`02_combine_tamilnadu.py`) onward was re-run against the corrected elevation on 2026-09-16; see `CHANGELOG.md`.

### 3. Sun-Event Times & Temporal Alignment (`00b_build_suntimes.py`)
- **UTC Time Base**: ERA5 reanalysis and NASA POWER satellite data are stored and retrieved in Coordinated Universal Time (UTC). Indian Standard Time (IST) is UTC + 5:30.
- **Solar Position Algorithm (SPA)**: For every point × every date in 2016–2025, computes exact UTC sunrise, solar noon, and sunset using `pvlib`'s implementation of the Reda & Andreas (2004) SPA algorithm.
- **Dataset Size**: **1,457,547 rows** (133 points × 3653 days × 3 events). Zero altitude (`alt = 0 m`) is assumed for sun-event calculations across the 150 m plain proxy.

### 4. ERA5 & NASA POWER Downloads (`01_download_era5_tamilnadu.py`, `01b_download_nasapower.py`)
- **Circular Window Sampling**: Downloads three narrow UTC hour windows around sunrise, solar noon, and sunset, using circular mod-24 logic to eliminate midnight UTC boundary wrap errors.
- **ERA5 Cache**: Downloads both instant and accumulated fields (240 NetCDF files).
- **NASA POWER Cache**: Pulls full hourly weather parameters (87,660 hours per point) for all 133 points across the 10-year span (1,330 JSON files).
- **CDS Zip-Quirk Fix (`00_unzip_accum.py`)**: Scans and extracts netCDF files that the CDS API returned as disguised ZIP archives.

---

## Differences from Rajasthan
- **Point Count**: 133 points for Tamil Nadu vs 320 points for Rajasthan, reflecting Tamil Nadu's smaller geographical footprint.
- **Elevation Script**: both states now have `00c_attach_elevation.py` (Tamil Nadu's added 2026-09-16) — no longer a difference.

---

## Status
**COMPLETE** — 133 points, 240 NetCDF files, 1330 NASA POWER JSON files, elevation attached to all 133 points (2026-09-16).

---

## Literature Support

| Component | Reference / Method | Source File / Details |
|---|---|---|
| Population Grid | GADM v4.1 + WorldPop 2020 UN-adjusted 100m raster | Framework doc §1.3 (N6 Novelty) |
| Solar Geometry / SPA | Reda & Andreas (2004) Solar Position Algorithm | `pvlib.location.Location.get_solarposition()` |
| Reanalysis Grid Alignment | ECMWF ERA5 0.25° grid specification | `02_DATA_SOURCES_AND_VARIABLES.md` |
| NASA POWER Cache | NASA POWER API hourly cache | `13_LITERATURE_MAPPING.md` |
| Flat Elevation Assumption | 150m coastal/plain proxy caveat | Framework doc §3 |
