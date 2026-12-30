# What 03 / 04 / 04b / 05 Actually Do

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

One record per script, in run order. "Physical" = real-unit values (°C,
W/m², %, etc). "Standardized"/"scaled" = transformed for ML, never for
reading physical meaning off directly.

---

## `03_plots_raw.py` — raw QA, before any cleaning

Runs directly on `climate_uttarakhand_points.csv` (02's output). Nothing here
writes anything back — it's a read-only sanity pass, meant to catch pipeline
bugs (timezone, units, source disagreement) while they're still cheap to fix.

| Plot | What it checks |
|---|---|
| A. Point map | Are the population points actually covering Uttarakhand, sized/colored by population as intended |
| B. Event profile | Does GHI/T_amb actually peak at "noon", not sunrise/sunset — the fastest way to catch a timezone bug |
| C. ERA5 vs NASA POWER | MBE/RMSE/correlation per variable — quantifies exactly how much the two independent sources disagree, before Phase 2 decides what to do about it |
| D. Missing-data heatmap | Which points/columns have real gaps vs physically-expected zeros |
| E. Seasonal boxplots | Sanity check against known Uttarakhand climatology (hot foothill/Terai summer Apr–Jun, southwest monsoon Jun–Sep, cold high-altitude winter Dec–Feb) |
| F. Multi-year trend | Catches a step-change in one specific year that would suggest a download/unit problem |

**If B shows noon isn't the peak, or C shows a large MBE, stop and fix that before running 04** — those two errors are exactly what the plan doc calls "most silent failures at this stage."

---

## `04_preprocess_uttarakhand.py` — Phase 2, Preprocessing & QC

13 steps, run in this order, on the long `(point_id, date, event)` table. After step 2, step 2b applies
per-season quantile mapping of daytime `era5_GHI` onto NASA POWER and recomputes `era5_CSI`.

1. **Dataset inspection.** Shape, dtypes, duplicate `(point_id, date, event)` rows, missing % per column — the baseline everything else is measured against.
2. **Physical validation.** Every column checked against a hard physical range (e.g. GHI in [0, 1400] W/m^2, T in [-30, 55] C, RH in [0, 100] %). Out-of-range -> `NaN`, never silently clipped (clipping hides how much data was actually bad). Solar fields (GHI/DNI/DHI/GHI_clearsky/CSI) are additionally forced to 0 whenever `era5_SZA >= 90 deg` — this is the night-masking check, applied per-row since every row here is already a discrete sun-event, not an hour in a continuous series.
3. **Hampel filter (MAD-based outlier flagging).** Per `(point_id, event)` series, a +/-15-occurrence rolling median/MAD — a point flagged as an outlier is set to `NaN`, never deleted, so imputation (step 4) handles it. *Occurrences, not hours* — the window is 15 prior/following instances of that same sun-event, i.e. roughly a month either side.
4. **Hierarchical imputation.** (a) linear interpolation for gaps <=3 occurrences within a series -> (b) forward/backward fill -> (c) point -> spatial-zone -> global median (the "zone" here is a throwaway KMeans grouping on lat/lon, built only as an imputation fallback — **not** the real Phase 4 climate clustering, kept clearly separate and labeled `impute_zone`) -> (d) MICE (`IterativeImputer`) for whatever's still missing after (a)-(c), fit on a sample.
5. **Temporal validation.** Confirms every `(point_id, event)` series has close to the expected number of daily rows, zero duplicate keys remain.
6. **Feature engineering.** Wind vector components (`W_dir_sin/cos`), `cloud_opacity = 1 - CSI`, `T_depression = T_amb - T_dew`, `is_daytime`, and a local-time (IST) decimal hour + solar hour angle — computed per-row since there's no fixed "hour" column in this schema (each sun-event happens at a different UTC hour depending on point and date).
7. **Lag features.** 1/7/30-occurrence lags of GHI, T_amb, RHum, W_spd, cloud_cover, CSI — computed within each `(point_id, event)` group, so "lag 7" means *the same sun-event 7 days earlier*, not 7 hours earlier.
8. **Rolling stats.** 7/30-occurrence trailing mean+std of the same columns.
9. **Delta features.** 1-occurrence (1-day) rate of change for T_amb, GHI, cloud_cover.
9c. **Lag-warmup drop.** The first 30 occurrences of every `(point_id, event)` series have no 30-days-prior lag to draw from, so those columns are legitimately `NaN` there — dropped now (about 1% of rows), *before* scaling sees them, rather than let step 4's imputation quietly paper over "too early in the series" as if it were a real gap.
9b. **Savitzky-Golay diagnostic.** One sample point/year, raw vs. polynomial-smoothed noon GHI — visual QA only (preserves the noon peak shape, unlike a moving average), doesn't touch the dataframe.
10. **Correlation analysis.** Pearson + Spearman over the daytime rows, saved as CSV + heatmap.
11. **VIF.** Variance Inflation Factor per feature — catches multivariate collinearity a pairwise correlation matrix can miss. Expect near-infinite VIF among GHI/DNI/DHI/CSI — they're algebraically related by construction (DNI and DHI are both derived from GHI), so this is structural, not a data problem; say so if you report it.
12. **Scaling.** `MinMaxScaler` fit **only on the first 70% of chronologically-sorted rows**, applied to the whole file — standard leakage prevention. Per-column scalers saved to `scalers.pkl`. This produces a **separate** file (`uttarakhand_cleaned_scaled.csv`) — Phase 3 must never read this one; it reads the physical-units file instead, because the signature indices (kWh/day, HDD18, etc.) are non-linear functions of physical values and would be silently corrupted by pre-scaling.
13. **Final validation (hard gate).** Zero NaN/Inf in the physical file, the *training portion* of the scaled file within [0,1] (val/test rows are allowed to exceed [0,1] if they contain a more extreme value than training ever saw — that's expected, not a bug), zero duplicate keys, all required columns present. Reports PASS/FAIL per check, writes everything to `qc_report.txt`.

**Outputs:** `uttarakhand_cleaned_physical.csv` (feeds 04b), `uttarakhand_cleaned_scaled.csv` + `scalers.pkl` (for later ML/DRL use), `qc_report.txt`, correlation/VIF/Yeo-Johnson CSVs, two diagnostic PNGs.

---

## `04b_climate_signature.py` — Phase 3, Climate Signature Construction

Reads the **physical-units** file only, plus `02b`'s
`tier2_signature_uttarakhand.csv`. Collapses each point's entire 10-year,
3x-daily record into one row — this is the object Phase 4 actually
clusters, not the raw data.

- **19 named indices** (Ta_mean, Ta_p95/p05, DTR, GHI_mean, GHI_daily_kWh, kt_mean, kt_std, SAI, CCI, cloudy_frac, HDD18, CDD24, RH_mean, HSI, wind_mean, seasonality, monsoon_index, elevation_m) — each one line of physical justification (see the script's Table-8-equivalent docstring). Every index is computed from what the 3-events/day sampling actually supports; two are explicitly flagged as proxies (DTR = noon-sunrise, not true max-min; monsoon_index = a JJAS *fraction*, not an absolute rainfall total, since precipitation is only sampled 3x/day) — wherever `02b`'s true daily-integral value exists it's used as the canonical column instead (see `02b`'s section for which indices that covers). `elevation_m` is real per-point elevation (see the elevation note below), not a proxy.
- **Tm_target and L_required** — the corrected v2.0 rule: `Tm_target = T_delivery + delta_T_approach` (PCM sits *above* delivery temperature so heat flows PCM->water during discharge; the earlier subtract-based rule had the sign backwards). Comes out to a constant 57 C here (50 + 7, indirect-system assumption) — held constant across all points by design, not tuned per cluster.
- **4 interaction terms** (GHI x kt_std, DTR x cloudy_frac, RH x (Ta-Tm), CCI x (1-SAI)). A 5th term,
  wind x (Ta-Tsoil), was removed — it reduced algebraically to a rescaled copy of `wind_mean`
  (`Tsoil = Ta - 3.0`, a constant offset), double-weighting wind rather than adding an independent
  interaction. See `05_PHASE_3_AUDIT.md`.
- **PCA on the correlated block only** (Ta_mean, Ta_p95, Ta_p05, HDD18, CDD24, RH_mean, elevation_m) — retained to 95% variance (typically 2-3 components). Solar/variability indices are deliberately kept *out* of PCA since they carry the discriminating signal.
- **Standardization** of the full signature matrix (z-scores), saved alongside the raw values.

**Outputs:** `climate_signature_uttarakhand.csv` (one row per point), `pca_loadings.csv`, correlation heatmap, per-index distribution plot, an Uttarakhand map colored by GHI_mean/monsoon_index.

**elevation note — RESOLVED (2026-09):** points used to use a flat 1200m
proxy from `02_combine_uttarakhand.py`, not real per-point elevation, and
this mattered more here than it would for a flatter state (populated
terrain spans ~200m Terai plains to ~2500m hill towns). Confirmed via
`pca_loadings.csv`: the proxy carried real weight (-0.33/0.59 on PC1/PC2)
before the fix. `00c_attach_elevation.py` now attaches real per-point
elevation from ERA5 geopotential; `elevation_m`'s post-fix loading is a
balanced ~0.37 on PC1 alongside temperature/humidity — real signal, not
an outsized artifact.

---

## `05_cluster_uttarakhand.py` — Phase 4, Climate Regime Clustering (Uttarakhand only)

Runs now, on Uttarakhand's own signature matrix alone — doesn't wait on
any other state. Fits a **Gaussian Mixture Model** (soft/probabilistic
clustering — not K-Means; the plan doc explicitly rejects K-Means here
because climate is a continuous gradient, not hard-boundaried), selects K
by a silhouette/Davies-Bouldin/Calinski-Harabasz rank vote, with a stated realistic silhouette acceptance band of 0.15-0.40 (a
very high silhouette would mean the signature collapsed to 1-2 dominant
variables, not that regimes are unusually crisp — say so if yours comes
out high, given only 45 points). Outputs both hard cluster labels and full
soft membership probabilities per point, plus population-weighted cluster
profiles.

The original multi-state script (`05_cluster_regions.py`) was deleted in the
2026-10-27 cleanup; it is in git history if cross-state clustering is ever needed.

---

## Quick numbering recap

```
02_combine_uttarakhand.py      -> climate_uttarakhand_points.csv       (Phase 1, done)
02b_build_daily_aggregates.py  -> tier2_signature_uttarakhand.csv      (Phase 2 Repair 1)
03_plots_raw.py                 -> QA plots, read-only                  (run before 04)
04_preprocess_uttarakhand.py    -> Phase 2                              (this doc)
04b_climate_signature.py        -> Phase 3                              (this doc)
05_cluster_uttarakhand.py       -> Phase 4, single-state                (this doc — runs now)
```
