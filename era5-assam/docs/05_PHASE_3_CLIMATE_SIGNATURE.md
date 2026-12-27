# 05 — Phase 3: Climate Signature

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Script:** `04b_climate_signature_assam.py`. This is Rajasthan `04b_climate_signature.py`, using `signature_lib.build_tier1_signature`. Design constants come from `config.py`: 50 °C delivery and 6 K approach, so Tm target = 56 °C.

## Construction (one row per point)
- **Tier 1 (ERA5 sun events):**
  - temperature at each event (means and percentiles);
  - diurnal gradient;
  - noon / sunset GHI and clearness;
  - sunrise RH and humidity-storage index (HSI);
  - noon / sunset wind;
  - daylength mean and amplitude.
- **Tier 2 (NASA POWER daily):** GHI_daily_kWh, SAI, kt mean / std, cloudy_frac, CCI, HDD18, CDD24, DTR_true, seasonality, monsoon_index.
- **PCM-facing quantities:**
  - `Tm_target_C` = 56.
  - `Tm_target_capped_C` (worst-month clearness cap) = 48.3–50.3 °C. All 80 points are capped.
  - `L_required` uses the reference T_mains = Ta − 2. The Assam basis is applied later, at cluster level ([06](06_PHASE_4_CLUSTERING.md)).
- **5 interaction terms:**
  - GHI × kt_std
  - DTR × cloudy_frac
  - RH_sunrise × (T_sunrise − Tm)
  - wind_sunset × (T_sunset − T_delivery)
  - CCI × (1 − SAI)
- **PCA on the temperature / elevation block** (Ta mean / p95 / p05, T sunrise / noon, HDD18, CDD24, elevation): 4 components, pinned for cross-state comparability.
  - Explained variance 83.1 / 12.6 / 1.9 / 1.5 % (cumulative 99.1 %).
  - PC1 ≈ "heat" (all temperature terms +, elevation −).
  - PC2 ≈ "cooling-vs-heating degree days" (CDD24 +0.68, HDD18 −0.61).

**Clustering matrix:** 35 `*_z` columns, of which 34 are non-constant (`Tm_target_C_z` is constant). lat, lon, population and raw PCA-block columns are excluded.

## Checks
- 19 feature pairs with |r| > 0.9 remain after the PCA step. Examples:
  - `L_required` vs PC1: r = −0.98 (both are linear in temperature);
  - SAI vs kt_daily_mean: r = 1.0 (identical by definition);
  - daylength mean vs amplitude: r = 1.0.

  This is the reference design and is reported, not altered. It gives extra weight to the temperature dimension.
- Outputs: `data/processed/climate_signature_assam.csv` (80 × 88); figures in `data/plots/signatures/` (`signature_distributions.png`, `signature_correlation_heatmap.png`, `point_signature_map.png`, plus the `.html` versions).
