# 10 — Phase 8: Recommendation Cards and Seasonal Sensitivity

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Recommendation cards (`09_recommendation_cards.py`)
- Pure aggregation of Phases 4, 6 and 7. The cross-phase cluster-identity check (fingerprint plus medoid) passed for all 4 clusters.
- Output: `outputs/recommendation_cards_assam.md`, with one card per cluster containing:
  1. identity
  2. climate signature
  3. derived targets
  4. screened candidates
  5–6. Rank 1/2/3 with criterion contributions
  7. physics context
  8. caveats
- The #1 pick is driven mainly by melting-point fitness in every cluster.

| Cluster | Recommended (Top-3, consensus order) | Note |
|---|---|---|
| 0 Southern Assam / Barak | savE OM49, savE OM46, RT50 | RT50 is the most weight-robust candidate |
| 1 Lower Brahmaputra valley | savE OM49, savE OM46, Paraffin/EG | OM49 is also the best in simulation |
| 2 Central north-bank (coolest) | savE OM46, savE OM49, n-Tricosane | only 10 feasible; OM46 is most robust (87 % MC) |
| 3 Upper Assam (cloudiest) | savE OM49, savE OM46, RT50 | charge-limited on winter days |
| 1 Lower Brahmaputra valley | savE OM49, savE OM46, n-Tricosane | OM49 is also the best in simulation |
| 2 Central north-bank (coolest) | savE OM46, savE OM49, n-Tricosane | only 10 feasible; OM46 is most robust (84 % MC) |
| 3 Upper Assam (cloudiest) | savE OM46, savE OM49, n-Tricosane | charge-limited on winter days |

## Seasonal sensitivity (`11_seasonal_pcm_sensitivity.py`)
- **Method.** The annual design basis is held fixed except for the seasonal ambient temperature, which changes T_mains and therefore L_required. The latent-heat floor uses each cluster's calibrated κ = 0.4. Survivors are re-ranked with TOPSIS per (cluster × IMD season).
- **v2 fixes:**
  - T_mains = max(5, Ta − 6), the Assam basis (the ported script used Ta − 2);
  - Assam season names, so all 4 seasons are analysed instead of 2.

| Cluster | Winter | Pre-Monsoon | Monsoon | Post-Monsoon |
|---|---|---|---|---|
| 0 (annual OM49) | **OM49** (L_req 451, n=8), no flip | Paraffin/EG (377, 13) | Paraffin/EG (336, 13) | Paraffin/EG (380, 13) |
| 1 (annual OM49) | **OM49** (450, 8), no flip | Paraffin/EG (369, 13) | Paraffin/EG (331, 13) | Paraffin/EG (377, 13) |
| 2 (annual OM46) | OM49 (481, 7) | OM49 (406, 10) | OM49 (361, 10) | OM49 (410, 10) |
| 3 (annual OM49) | **OM49** (464, 7), no flip | Paraffin/EG (397, 13) | Paraffin/EG (343, 13) | Paraffin/EG (394, 13) |

Paraffin/EG = paraffin / expanded-graphite composite (85.56 % paraffin).

- **13 of 16** cases change #1 PCM from the annual pick. Read with care: the annual pick is the four-method Borda consensus, but seasons are re-ranked with TOPSIS only, so part of this count is a method mismatch rather than a season effect.
- Winter's higher heat demand favours OM49 (224 kJ/kg at Tm 49 °C, the best melting-point fit just under the charging ceiling).
- Warmer seasons favour the conductive paraffin/EG composite, except in cluster 2, where that composite is not feasible.
- This is direct evidence for seasonally adaptive operation (Objective 3).

**Outputs:** `seasonal_pcm_sensitivity_assam.csv`, `outputs/seasonal_pcm_sensitivity_assam.md`, `data/plots/qc/qc_seasonal_pcm_flip_heatmap.html`.
