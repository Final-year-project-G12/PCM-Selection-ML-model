# 06 — Phase 4: Climate Regime Clustering

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Scripts**
- `05_cluster_assam.py`: Rajasthan `05_cluster_rajasthan.py` with `STATE_NAME = "assam"`.
- `cluster_lib.py`: identical to Rajasthan and Tamil Nadu.
- `05a_level_b_regime_shift_assam.py`: Rajasthan Level B.
- `06_prepare_phase4_inputs_assam.py`: applies the Assam design basis.

## Level A: spatial regimes
- **Model:** `GaussianMixture(covariance_type="diag", n_init=5)` on the 34 non-constant `*_z` columns, K = 2..12.
  - Each K is also scored with BIC, AIC, silhouette, Davies–Bouldin, Calinski–Harabasz, bootstrap ARI (50 resamples) and a K-Means silhouette baseline.
  - No population weighting in the fit (the sampling is already population-weighted).
- **K rule** (`suggest_k`, shared with Tamil Nadu):
  1. K in the expected single-state range 2–4 and silhouette in [0.15, 0.35] → highest bootstrap ARI;
  2. otherwise, any in-band K → highest bootstrap ARI;
  3. otherwise, lowest BIC.

| K | BIC | Silhouette | DB | CH | Bootstrap ARI | In band |
|---|---|---|---|---|---|---|
| 2 | 5833 | 0.359 | 1.07 | 28.9 | 0.413 | no (> 0.35) |
| 3 | 5093 | 0.238 | 1.60 | 25.6 | 0.432 | yes |
| **4** | **4549** | **0.297** | **1.31** | **31.5** | **0.675** | **yes → chosen (tier 1)** |
| 5 | 4169 | 0.301 | 1.10 | 30.8 | 0.678 | yes (outside the 2–4 range) |
| 8 | 2978 | 0.341 | 1.10 | 31.6 | 0.701 | yes |
| 12 | 1126 | 0.353 | 0.86 | 25.5 | 0.652 | no (> 0.35) |

- BIC decreases across the whole range, with no interior minimum (diagonal GMM, 34 features, 80 points), so BIC cannot choose K. This matches Rajasthan.
- Full table: `data/processed/bic_selection_assam.csv`.
- **Labels:** relabelled by ascending mean latitude, so cluster 0 is the southernmost.
- **Robustness:**
  - K=4 is the most seed-stable K in 2–5 (10-seed ARI 0.928, from the 28 Nov run, not recomputed after the 20 Dec re-run);
  - Uttarakhand's criteria (Davies–Bouldin, Calinski–Harabasz, seed stability, silhouette 0.15–0.40) also give 4;
  - the partition does not change under 60 °C / 7 K design constants.

## Regimes (population-weighted profiles; design basis applied by `06`)
| Cluster | Points | Pop. (M) | Mean lat / lon | Ta (°C) | GHI (kWh/m²/day) | kt | Cloudy days | Sunrise RH (%) | DTR (K) | Tm cap (°C) | L_required (kJ/kg) | Medoid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 Southern Assam / Barak and hills | 21 | 7.6 | 25.8 / 93.4 | 25.7 | 4.43 | 0.772 | 2.6 % | 91.1 | 9.8 | 49.4 | 381 | ASP_0062 |
| 1 Lower / western Brahmaputra valley | 30 | 14.5 | 26.2 / 91.4 | 26.0 | 4.26 | 0.773 | 2.8 % | 89.5 | 9.2 | 49.8 | 376 | ASP_0005 |
| 2 Central north-bank band (coolest) | 16 | 4.7 | 26.7 / 92.0 | 23.7 | 4.28 | 0.771 | 2.7 % | 85.8 | 8.6 | 49.4 | 406 | ASP_0039 |
| 3 Upper Assam (cloudiest) | 13 | 4.0 | 27.3 / 94.9 | 24.7 | 3.96 | 0.696 | 7.0 % | 91.6 | 9.4 | 49.4 | 393 | ASP_0045 |

- **Design basis** (`06_prepare_phase4_inputs_assam.py`):
  - L_required = SHARE_PCM × 300 L × c_p × (50 − T_mains) / 50 kg, with T_mains = max(5, Ta − 6). Population-weighted per cluster.
  - The reference value (Ta − 2) is kept as `L_required_kJ_per_kg_ref_Ta_minus_2` (326–356 kJ/kg).
- **Medoid:** the point nearest the cluster centroid in the 35-column z space. Same method as `physics_lib.find_medoid`.
- **Membership:** GMM membership probabilities saturate at about 1.0 for all 80 points, so only the hard labels carry information.
- **Köppen validation:** not run (raster absent).

## Level B: seasonal regime shift (`05a`)
- **Input:** one Tier-1 signature per point per IMD season (320 rows), freshly standardized; K = 2..8.
- **Chosen K = 8.**
  - Every K from 2 to 7 has silhouette above 0.35, the band ceiling, because season separates the rows almost perfectly.
  - So tier 1 is empty, and K=8 is the only in-band K.
  - K=3 would be the most stable (bootstrap ARI 0.946).
- **Result:**
  - 80/80 points change cluster across seasons.
  - Season tautology: ARI 0.686, NMI 0.817.
  - Each Level-B cluster is a single season, split into two spatial sub-regimes (contingency: `data/processed/level_b_season_contingency_assam.csv`).
- **Reading:** Level B mostly re-discovers the seasons. The within-season spatial split is the only information beyond season. Report it as such, not as 8 distinct regimes.
- **Figure:** `data/plots/qc/qc_level_b_regime_shift_sankey.html`.

**Figures:** `data/plots/objective1/02_climate_regime_map*.{png,html}`, `verify_clustering/` (6), `clustering/interactive/` (4), `outputs/qc_k_selection_curve_assam.html`, `outputs/qc_cluster_map_assam.html`, `outputs/cluster_profile_cards_assam.md`.
