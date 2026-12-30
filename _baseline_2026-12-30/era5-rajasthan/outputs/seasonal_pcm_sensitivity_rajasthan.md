# Seasonal PCM Sensitivity — Rajasthan

Post-Phase-6 analysis: Level-A clusters and each cluster's annual blended (entropy + Table-13 prior, lambda=0.5, HSI-reweighted corrosion) MCDM weight vector are held FIXED; only the climate-dependent `L_required` is recomputed per season, then the candidate pool is re-ranked with TOPSIS. This is NOT a re-clustering — for that see `05a_level_b_regime_shift_rajasthan.py`.


## Cluster 0  (annual/Phase-6 #1: **savE® OM55**, latent-heat floor at calibrated kappa=0.0)

| Season | Ta_mean | L_required | #1 PCM | #2 PCM | #3 PCM | Flips? |
|---|---|---|---|---|---|---|
| Winter | 19.9 C | 529 | Palmitic-stearic acid/Expanded graphite | savE® OM55 | Myristic acid/NBR-0.5 | **YES** |
| Summer | 31.5 C | 383 | Palmitic-stearic acid/Expanded graphite | savE® OM55 | Myristic acid/NBR-0.5 | **YES** |
| Monsoon | 29.9 C | 404 | Palmitic-stearic acid/Expanded graphite | savE® OM55 | Myristic acid/NBR-0.5 | **YES** |
| Retreat | 26.8 C | 442 | Palmitic-stearic acid/Expanded graphite | savE® OM55 | Myristic acid/NBR-0.5 | **YES** |

## Cluster 1  (annual/Phase-6 #1: **PureTemp 60**, latent-heat floor at calibrated kappa=0.5)

| Season | Ta_mean | L_required | #1 PCM | #2 PCM | #3 PCM | Flips? |
|---|---|---|---|---|---|---|
| Winter | 19.2 C | 538 | (< 2 survivors) | - | - | - |
| Summer | 31.7 C | 380 | PureTemp 60 | CrodaTherm 60 | n-Heptacosane (C27) | No |
| Monsoon | 32.1 C | 375 | PureTemp 60 | CrodaTherm 60 | n-Heptacosane (C27) | No |
| Retreat | 28.5 C | 421 | PureTemp 60 | CrodaTherm 60 | n-Heptacosane (C27) | No |

## Cluster 2  (annual/Phase-6 #1: **Palmitic-stearic acid/Expanded graphite**, latent-heat floor at calibrated kappa=0.3)

| Season | Ta_mean | L_required | #1 PCM | #2 PCM | #3 PCM | Flips? |
|---|---|---|---|---|---|---|
| Winter | 17.7 C | 556 | n-Heptacosane (C27) | PlusICE A58 | PureTemp 58 | **YES** |
| Summer | 30.5 C | 395 | n-Heptacosane (C27) | PlusICE A58 | PureTemp 58 | **YES** |
| Monsoon | 31.4 C | 384 | n-Heptacosane (C27) | PlusICE A58 | PureTemp 58 | **YES** |
| Retreat | 26.9 C | 441 | n-Heptacosane (C27) | PlusICE A58 | PureTemp 58 | **YES** |