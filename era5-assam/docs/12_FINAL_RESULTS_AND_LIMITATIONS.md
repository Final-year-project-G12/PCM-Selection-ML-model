# 12 — Final Results and Limitations

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Answer to Objective 1 (Assam)
| Climate regime | Points / population | Defining traits | Recommended PCMs (Top-3) |
|---|---|---|---|
| C0 Southern Assam / Barak and hills | 21 / 7.6 M | sunniest (4.43 kWh/m²/day), largest DTR | **savE OM49**, savE OM46, RT50 |
| C1 Lower / western Brahmaputra valley | 30 / 14.5 M | warmest (26.0 °C), windiest | **savE OM49**, savE OM46, Paraffin/EG |
| C2 Central north-bank band | 16 / 4.7 M | coolest (23.7 °C), driest mornings, highest heat demand (406 kJ/kg) | **savE OM46**, savE OM49, n-Tricosane |
| C3 Upper Assam | 13 / 4.0 M | cloudiest (kt 0.70, 7 % cloudy days), lowest solar | **savE OM49**, savE OM46, RT50 |

- **Shared leaders:** savE OM49 and savE OM46 take the first two places in every cluster. The charging ceiling is about 49.4 °C in every cluster.
- **Regional differences** show up in the order, robustness and seasonal choice rather than in the set:
  - OM49 is #1 in C0, C1 and C3; OM46 is #1 in the cool C2.
  - OM46 is most robust in C2 (87 % Monte-Carlo Top-3).
  - RT50 is the most weight-robust candidate in C0, C1 and C3.

## Limitations (report in the paper)
1. **MCDM methods agree moderately** (Kendall's W 0.66–0.69). GRA now includes column normalisation (`gra()` in `08_mcdm_ranking.py`, corrected 2026-12-30), and all Assam results here were rerun with it. Rajasthan and Tamil Nadu have not been corrected.
2. **Entropy weighting is load-bearing.** Tm fitness gets 51–55 % of the entropy weight. With literature-prior weights only, the Top-3 is savE OM49, savE OM46 and n-Docosane in C0, C1 and C3, and savE OM49, n-Docosane and RT45HC in C2.
3. **Physics model:**
   - The 50 kg PCM tank gives a lower solar fraction than a plain tank (−13.7 %).
   - Solar fraction separates the leading candidates only weakly, and rankings change with PCM mass.
   - Supercooling has no effect.
   - The lumped capsule melts faster than CFD.
4. **Physics agreement is partly built in:** it is driven by the shared melting-point criterion. The legacy ρ of `10_physics_validation.py` should not be quoted. `common_simulation/outputs_v2/RESULTS.md`, design (a), gives ρ = +0.54 / +0.57 / +0.60 / +0.57 for C0–C3. The MCDM Top-1 loses 27.9 kWh/yr in C2 and 0.0 in C0, C1 and C3. No added value over Tm-only is shown. The simulator is not validated against an experiment. The C1 and C2 medoids (ASP_0005, ASP_0039) have identical NASA POWER hourly files for 2016–2025, so their simulations are not independent.
5. **ERA5 vs POWER at noon:** r = 0.67 (Rajasthan rule: MANUAL_REVIEW); sunrise / sunset agree at 0.93 / 0.95 once the hours are aligned. This is mitigated by per-season quantile mapping and by POWER-based daily indices.
6. **Clustering:**
   - GMM memberships saturate at about 1, so the soft memberships carry no information.
   - 19 feature pairs have |r| > 0.9, which over-weights temperature.
   - BIC has no interior minimum, so K comes from the silhouette band plus bootstrap rule.
7. **Level B** mostly re-discovers the seasons (ARI 0.69). K=8 there is a consequence of the rule.
8. **Data gaps:**
   - Köppen validation was not run (no raster).
   - `monsoon_index` is a proxy (no POWER precipitation).
   - Cost is missing for all PCMs.
   - Corrosion is a structural proxy.
9. **Charging ceiling:** a heuristic (linear clearness collapse) that the physics model exceeds (the tank reaches 55–60 °C). It is conservative, and it is the binding feasibility constraint (removes 48 of 62).
