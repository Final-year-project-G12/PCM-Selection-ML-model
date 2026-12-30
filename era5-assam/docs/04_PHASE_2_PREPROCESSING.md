# 04 — Phase 2: Preprocessing and Quality Control

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Scripts**
- `00_adapt_daily_to_rajasthan_format.py`: Tier-2 summary.
- `04_preprocess_assam.py`: Rajasthan `04_preprocess_rajasthan.py`. Only file names and the season list were changed.

## Tier-2 daily summary (NASA POWER, 80 points × 3,652 days)
Rajasthan's `build_summary()` is copied verbatim:
- `SAI = kt_daily_mean`
- `cloudy_frac` = share of days with kt < 0.3
- `CCI` = correlation between daily GHI and clear-sky GHI
- HDD18 and CDD24, annualised
- `DTR_true` = daily max − min T2M
- seasonality = coefficient of variation of monthly GHI
- monsoon_index (GHI-fraction proxy)

Ranges across points:

| Index | Range |
|---|---|
| GHI | 3.56–4.59 kWh/m²/day |
| kt | 0.61–0.80 |
| cloudy_frac | 2.1–8.8 % |
| DTR | 7.9–10.8 K |
| HDD18 | 52–477 °C·day/year |
| CDD24 | 88–933 °C·day/year |

The daily integrals come from Assam's `02b`, rebuilt from the raw hourly POWER files (`data/raw/nasapower/`) and identical to the stored table. It groups by IST calendar day and sums the hourly means. This is correct for Assam; Rajasthan's version uses UTC days with a trapezoid, which would split each Assam day at 05:30 IST.

## 13-step preprocessing (sun-event table, 876,720 rows)
| Step | Result |
|---|---|
| 1. Inspection | 42 columns (39 + 3 hour-alignment audit columns), 0 duplicate (point, date, event) rows |
| 2. Physical bounds; SZA ≥ 90° night mask | out-of-range values → NaN; night GHI = 0 |
| 2b. Per-season quantile mapping ERA5 GHI → POWER (daytime) | Winter MBE 3.00 → −0.02; Pre-Monsoon 21.21 → −0.01; Monsoon −42.85 → −0.07; Post-Monsoon 1.76 → 0.06 W/m² (`data/preprocessed/ghi_quantile_mapping_report.csv`), on hour-aligned pairs ([03](03_PHASE_1_DATA_COLLECTION.md)) |
| 3. Hampel filter (±15 occurrences, same point × event) | flagged → NaN: GHI 4.86 %, T 1.46 %, RH 1.53 %, wind 2.24 %, cloud 9.36 % |
| 3b. Yeo-Johnson skew | diagnostic only (`yeo_johnson_skew.csv`) |
| 4. Hierarchical imputation | 224 cells left after interpolation / ffill / bfill; 0 after point, zone and global median; MICE not needed |
| 5. Temporal validation | passed |
| 6–9. Feature engineering, lags (1/7/30 occurrences), rolling (7/30), deltas | 7,200 lag-warm-up rows dropped → 869,520 rows |
| 10–11. Pearson / Spearman correlation, VIF | reported (`correlation_*.csv`, `vif_report.csv`); nothing dropped |
| 12. MinMax scaling (first 70 % chronologically) | `assam_cleaned_scaled.csv`; not used by Phase 3 |
| 13. Final validation | passed |

**Outputs**
- `data/preprocessed/assam_cleaned_physical.csv`: physical units, read by Phase 3.
- QC report: `qc_report.txt`.

**Figures:** `data/plots/raw/`, `raw_interactive/`, `post_preprocess/`, `post_preprocess_interactive/`, `verify_preprocessing/`, `preprocess/`.

**Input.** `climate_assam_points.csv` from the hour-aligned `02_combine_assam.py` (v2 fix, [03](03_PHASE_1_DATA_COLLECTION.md)).

**Season fix (v2).** The ported script listed Rajasthan seasons, so the first v2 run quantile-mapped only Winter and Monsoon. With Assam's IMD seasons, all four are mapped. The clustering partition and every downstream result were unchanged by the fix (ARI 1.0).
