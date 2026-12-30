# Objective 1: before and after the uniform pipeline (2026-12-30)

Old = the per-state results on disk (copied to `_baseline_2026-12-30/`). New = `o1_uniform/`. PCM names are followed by melting point.

## Rajasthan (delivery 60 °C)

| regime | old_top3 | new_top3 | in_both |
|---|---|---|---|
| 0 | savE® OM55 (55 °C); Palmitic-stearic acid/Expanded graphite (55 °C); Myristic acid/NBR-0.5 (55 °C) | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) | 0 |
| 1 | PureTemp 60 (61 °C); CrodaTherm 60 (60 °C); n-Heptacosane (C27) (59 °C) | PureTemp 60 (61 °C); CrodaTherm 60 (60 °C); n-Heptacosane (C27) (59 °C) | 3 |
| 2 | Palmitic-stearic acid/Expanded graphite (55 °C); n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C) | n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C); PlusICE A58 (58 °C) | 2 |

Design basis and candidate pool:

| cluster_id | n_points | Tm_target_C | Tm_target_capped_C | L_required_kJ_per_kg | n_survivors | kappa | latent_floor_used | window_widen_K |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 109.0 | 67.0 | 55.5 | 401.3 | 9.0 | 0.5 | 200.7 | 8.0 |
| 1.0 | 83.0 | 67.0 | 61.1 | 390.9 | 14.0 | 0.5 | 195.4 | 8.0 |
| 2.0 | 128.0 | 67.0 | 59.2 | 406.6 | 11.0 | 0.5 | 203.3 | 8.0 |

Delivery-temperature sensitivity:

| delivery_C | regime | candidates | top3 |
|---|---|---|---|
| 45 | 0 | 6 | savE® OM42 (44 °C); n-Docosane (C22) (44 °C); RT44HC (42 °C) |
| 45 | 1 | 8 | savE® OM42 (44 °C); savE® OM46 (47 °C); n-Docosane (C22) (44 °C) |
| 45 | 2 | 8 | savE® OM42 (44 °C); n-Docosane (C22) (44 °C); RT45HC (45 °C) |
| 55 | 0 | 13 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); Paraffin/HDPE PCM2 (51 °C) |
| 55 | 1 | 10 | n-Hexacosane (C26) (56 °C); RT57HC (56 °C); PureTemp 53 (53 °C) |
| 55 | 2 | 9 | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) |
| 60 | 0 | 9 | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) |
| 60 | 1 | 14 | PureTemp 60 (61 °C); CrodaTherm 60 (60 °C); n-Heptacosane (C27) (59 °C) |
| 60 | 2 | 11 | n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C); PlusICE A58 (58 °C) |

## Tamilnadu (delivery 60 °C)

| regime | old_top3 | new_top3 | in_both |
|---|---|---|---|
| 0 | RT57HC (56 °C); n-Hexacosane (C26) (56 °C); PureTemp 58 (58 °C) | n-Octacosane (C28) (62 °C); n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C) | 1 |
| 1 | RT57HC (56 °C); n-Hexacosane (C26) (56 °C); n-Pentacosane (C25) (54 °C) | PureTemp 60 (61 °C); CrodaTherm 60 (60 °C); n-Heptacosane (C27) (59 °C) | 0 |
| 2 | RT57HC (56 °C); n-Pentacosane (C25) (54 °C); n-Hexacosane (C26) (56 °C) | n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C); n-Hexacosane (C26) (56 °C) | 1 |

Design basis and candidate pool:

| cluster_id | n_points | Tm_target_C | Tm_target_capped_C | L_required_kJ_per_kg | n_survivors | kappa | latent_floor_used | window_widen_K |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 46.0 | 67.0 | 61.9 | 370.3 | 9.0 | 0.6 | 222.2 | 8.0 |
| 1.0 | 41.0 | 67.0 | 61.1 | 401.6 | 12.0 | 0.5 | 200.8 | 8.0 |
| 2.0 | 46.0 | 67.0 | 61.4 | 369.9 | 8.0 | 0.6 | 221.9 | 8.0 |

Delivery-temperature sensitivity:

| delivery_C | regime | candidates | top3 |
|---|---|---|---|
| 45 | 0 | 9 | savE® OM42 (44 °C); RT50 (48 °C); savE® OM46 (47 °C) |
| 45 | 1 | 8 | savE® OM42 (44 °C); savE® OM46 (47 °C); n-Docosane (C22) (44 °C) |
| 45 | 2 | 8 | savE® OM42 (44 °C); savE® OM46 (47 °C); RT50 (48 °C) |
| 55 | 0 | 9 | savE® OM55 (55 °C); n-Hexacosane (C26) (56 °C); RT57HC (56 °C) |
| 55 | 1 | 10 | n-Hexacosane (C26) (56 °C); RT57HC (56 °C); PureTemp 53 (53 °C) |
| 55 | 2 | 11 | savE® OM55 (55 °C); RT57HC (56 °C); n-Hexacosane (C26) (56 °C) |
| 60 | 0 | 9 | n-Octacosane (C28) (62 °C); n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C) |
| 60 | 1 | 12 | PureTemp 60 (61 °C); CrodaTherm 60 (60 °C); n-Heptacosane (C27) (59 °C) |
| 60 | 2 | 8 | n-Heptacosane (C27) (59 °C); PureTemp 58 (58 °C); n-Hexacosane (C26) (56 °C) |

## Uttarakhand (delivery 50 °C)

Regimes changed (4 → 2), so old and new regimes do not pair up.

| old_regime | old_top3 |
|---|---|
| 0 | PureTemp 58 (58 °C); n-Octacosane (C28) (62 °C); PlusICE A58 (58 °C) |
| 1 | PureTemp 58 (58 °C); n-Octacosane (C28) (62 °C); PlusICE A58 (58 °C) |
| 2 | PureTemp 58 (58 °C); savE® OM55 (55 °C); Palmitic-stearic acid/Expanded graphite (55 °C) |
| 3 | PureTemp 53 (53 °C); n-Hexacosane (C26) (56 °C); RT57HC (56 °C) |

| new_regime | new_top3 |
|---|---|
| 0 | savE® OM49 (49 °C); savE® OM46 (47 °C); RT50 (48 °C) |
| 1 | savE® OM42 (44 °C); n-Docosane (C22) (44 °C); RT45HC (45 °C) |

Design basis and candidate pool:

| cluster_id | n_points | Tm_target_C | Tm_target_capped_C | L_required_kJ_per_kg | n_survivors | kappa | latent_floor_used | window_widen_K |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 15.0 | 57.0 | 49.6 | 313.8 | 12.0 | 0.5 | 156.9 | 4.0 |
| 1.0 | 30.0 | 57.0 | 47.0 | 383.3 | 8.0 | 0.4 | 153.3 | 8.0 |

Delivery-temperature sensitivity:

| delivery_C | regime | candidates | top3 |
|---|---|---|---|
| 45 | 0 | 7 | savE® OM42 (44 °C); RT45HC (45 °C); n-Docosane (C22) (44 °C) |
| 45 | 1 | 2 | RT44HC (42 °C); Myristic-Palmitic eutectic (58/42) (43 °C) |
| 50 | 0 | 12 | savE® OM49 (49 °C); savE® OM46 (47 °C); RT50 (48 °C) |
| 50 | 1 | 8 | savE® OM42 (44 °C); n-Docosane (C22) (44 °C); RT45HC (45 °C) |
| 55 | 0 | 12 | PureTemp 53 (53 °C); Myristic acid (C14) (53 °C); n-Tetracosane (C24) (52 °C) |
| 55 | 1 | 12 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); Paraffin/HDPE PCM6 (50 °C) |

## Assam (delivery 50 °C)

| regime | old_top3 | new_top3 | in_both |
|---|---|---|---|
| 0 | savE® OM49 (49 °C); savE® OM46 (47 °C); RT50 (48 °C) | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) | 0 |
| 1 | savE® OM49 (49 °C); savE® OM46 (47 °C); Paraffin/Expanded graphite (85.56% paraffin) (49 °C) | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); Paraffin/HDPE PCM6 (50 °C) | 0 |
| 2 | savE® OM46 (47 °C); savE® OM49 (49 °C); n-Tricosane (C23) (48 °C) | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) | 0 |
| 3 | savE® OM49 (49 °C); savE® OM46 (47 °C); RT50 (48 °C) | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) | 0 |

Design basis and candidate pool:

| cluster_id | n_points | Tm_target_C | Tm_target_capped_C | L_required_kJ_per_kg | n_survivors | kappa | latent_floor_used | window_widen_K |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 21.0 | 57.0 | 50.2 | 296.9 | 10.0 | 0.6 | 178.1 | 4.0 |
| 1.0 | 30.0 | 57.0 | 50.6 | 292.6 | 12.0 | 0.6 | 175.6 | 4.0 |
| 2.0 | 16.0 | 57.0 | 50.2 | 321.7 | 13.0 | 0.5 | 160.8 | 8.0 |
| 3.0 | 13.0 | 57.0 | 50.2 | 308.7 | 9.0 | 0.6 | 185.2 | 4.0 |

Delivery-temperature sensitivity:

| delivery_C | regime | candidates | top3 |
|---|---|---|---|
| 45 | 0 | 7 | savE® OM42 (44 °C); RT45HC (45 °C); n-Docosane (C22) (44 °C) |
| 45 | 1 | 7 | RT45HC (45 °C); savE® OM42 (44 °C); n-Docosane (C22) (44 °C) |
| 45 | 2 | 7 | savE® OM42 (44 °C); RT45HC (45 °C); n-Docosane (C22) (44 °C) |
| 45 | 3 | 7 | savE® OM42 (44 °C); RT45HC (45 °C); n-Docosane (C22) (44 °C) |
| 50 | 0 | 10 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) |
| 50 | 1 | 12 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); Paraffin/HDPE PCM6 (50 °C) |
| 50 | 2 | 13 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) |
| 50 | 3 | 9 | savE® OM50 (50 °C); Paraffin/HDPE PCM3 (50 °C); PlusICE A50 (50 °C) |
| 55 | 0 | 9 | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) |
| 55 | 1 | 9 | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) |
| 55 | 2 | 12 | PureTemp 53 (53 °C); RT54HC (54 °C); Myristic acid (C14) (53 °C) |
| 55 | 3 | 8 | PureTemp 53 (53 °C); n-Pentacosane (C25) (54 °C); n-Tetracosane (C24) (52 °C) |

## Köppen-Geiger check (report only)

| state | n_points | n_regimes | n_classes | largest_class_share | ari | nmi |
|---|---|---|---|---|---|---|
| rajasthan | 320 | 3 | 4 | 0.634 | 0.279 | 0.382 |
| tamilnadu | 133 | 3 | 3 | 0.737 | 0.067 | 0.15 |
| uttarakhand | 45 | 2 | 2 | 0.889 | -0.068 | 0.098 |
| assam | 80 | 4 | 3 | 0.7 | 0.005 | 0.192 |

## Uttarakhand feature-set test

| features | n_features | rule_k | spatial_block_ari | smallest_cluster | adopted |
|---|---|---|---|---|---|
| current_24 | 24 | 4 | 0.457 | 3 | False |
| common_35 | 35 | 2 | 0.481 | 15 | True |

## Common-plant simulation, headline delivery (unvalidated model)

Gain = auxiliary energy saved against a water-only tank, kWh per year.

| state | delivery_C | cluster_id | case | pcm | gain_vs_water_kWh | gain_pct_demand |
|---|---|---|---|---|---|---|
| rajasthan | 60.0 | 0 | new1 | PureTemp 53 | 49.6 | 2.0 |
| rajasthan | 60.0 | 0 | new2 | n-Pentacosane (C25) | 49.9 | 2.0 |
| rajasthan | 60.0 | 0 | new3 | n-Tetracosane (C24) | 46.2 | 1.8 |
| rajasthan | 60.0 | 0 | old1 | savE® OM55 | 39.7 | 1.6 |
| rajasthan | 60.0 | 1 | new1 | PureTemp 60 | 68.5 | 2.8 |
| rajasthan | 60.0 | 1 | new2 | CrodaTherm 60 | 59.5 | 2.4 |
| rajasthan | 60.0 | 1 | new3 | n-Heptacosane (C27) | 66.2 | 2.7 |
| rajasthan | 60.0 | 1 | old1 | PureTemp 60 | 68.5 | 2.8 |
| rajasthan | 60.0 | 2 | new1 | n-Heptacosane (C27) | 48.6 | 1.9 |
| rajasthan | 60.0 | 2 | new2 | PureTemp 58 | 55.1 | 2.2 |
| rajasthan | 60.0 | 2 | new3 | PlusICE A58 | 46.1 | 1.8 |
| rajasthan | 60.0 | 2 | old1 | Palmitic-stearic acid/Expanded graphite | 37.9 | 1.5 |
| tamilnadu | 60.0 | 0 | new1 | n-Octacosane (C28) | 82.7 | 3.4 |
| tamilnadu | 60.0 | 0 | new2 | n-Heptacosane (C27) | 78.0 | 3.2 |
| tamilnadu | 60.0 | 0 | new3 | PureTemp 58 | 79.7 | 3.3 |
| tamilnadu | 60.0 | 0 | old1 | RT57HC | 84.4 | 3.5 |
| tamilnadu | 60.0 | 1 | new1 | PureTemp 60 | 52.2 | 2.0 |
| tamilnadu | 60.0 | 1 | new2 | CrodaTherm 60 | 48.8 | 1.9 |
| tamilnadu | 60.0 | 1 | new3 | n-Heptacosane (C27) | 58.1 | 2.3 |
| tamilnadu | 60.0 | 1 | old1 | RT57HC | 67.5 | 2.6 |
| tamilnadu | 60.0 | 2 | new1 | n-Heptacosane (C27) | 78.2 | 3.3 |
| tamilnadu | 60.0 | 2 | new2 | PureTemp 58 | 79.5 | 3.3 |
| tamilnadu | 60.0 | 2 | new3 | n-Hexacosane (C26) | 87.1 | 3.7 |
| tamilnadu | 60.0 | 2 | old1 | RT57HC | 83.7 | 3.5 |
| uttarakhand | 50.0 | 0 | new1 | savE® OM49 | 73.1 | 3.8 |
| uttarakhand | 50.0 | 0 | new2 | savE® OM46 | 49.7 | 2.6 |
| uttarakhand | 50.0 | 0 | new3 | RT50 | 39.2 | 2.0 |
| uttarakhand | 50.0 | 1 | new1 | savE® OM42 | 35.4 | 1.4 |
| uttarakhand | 50.0 | 1 | new2 | n-Docosane (C22) | 46.7 | 1.8 |
| uttarakhand | 50.0 | 1 | new3 | RT45HC | 45.0 | 1.7 |
| assam | 50.0 | 0 | new1 | savE® OM50 | 63.8 | 3.2 |
| assam | 50.0 | 0 | new2 | Paraffin/HDPE PCM3 | 53.7 | 2.7 |
| assam | 50.0 | 0 | new3 | PlusICE A50 | 48.6 | 2.5 |
| assam | 50.0 | 0 | old1 | savE® OM49 | 72.7 | 3.7 |
| assam | 50.0 | 1 | new1 | savE® OM50 | 61.1 | 3.2 |
| assam | 50.0 | 1 | new2 | Paraffin/HDPE PCM3 | 50.8 | 2.6 |
| assam | 50.0 | 1 | new3 | Paraffin/HDPE PCM6 | 50.8 | 2.6 |
| assam | 50.0 | 1 | old1 | savE® OM49 | 68.0 | 3.5 |
| assam | 50.0 | 2 | new1 | savE® OM50 | 55.0 | 2.7 |
| assam | 50.0 | 2 | new2 | Paraffin/HDPE PCM3 | 44.6 | 2.2 |
| assam | 50.0 | 2 | new3 | PlusICE A50 | 39.2 | 2.0 |
| assam | 50.0 | 2 | old1 | savE® OM46 | 45.6 | 2.3 |
| assam | 50.0 | 3 | new1 | savE® OM50 | 51.3 | 2.7 |
| assam | 50.0 | 3 | new2 | Paraffin/HDPE PCM3 | 42.0 | 2.2 |
| assam | 50.0 | 3 | new3 | PlusICE A50 | 37.1 | 2.0 |
| assam | 50.0 | 3 | old1 | savE® OM49 | 55.9 | 3.0 |
