# 12 — Final Results and Limitations

## Answer to Objective 1 (Assam)
| Climate regime | Points / population | Defining traits | Recommended PCMs (Top-3) |
|---|---|---|---|
| C0 Southern Assam / Barak and hills | 21 / 7.6 M | sunniest (4.43 kWh/m²/day), largest DTR | **savE OM46**, savE OM49, n-Tricosane |
| C1 Lower / western Brahmaputra valley | 30 / 14.5 M | warmest (26.0 °C), windiest | **savE OM49**, savE OM46, n-Tricosane |
| C2 Central north-bank band | 16 / 4.7 M | coolest (23.7 °C), driest mornings, highest heat demand (406 kJ/kg) | **savE OM46**, savE OM49, n-Tricosane |
| C3 Upper Assam | 13 / 4.0 M | cloudiest (kt 0.70, 7 % cloudy days), lowest solar | **savE OM46**, savE OM49, n-Tricosane |

- **One shortlist for all of Assam:** savE OM46, savE OM49 and n-Tricosane, all with Tm 47–49 °C, just under the about 49.4 °C charging ceiling that every cluster shares.
- **Regional differences** show up in the order, robustness and seasonal choice rather than in the set:
  - OM49 is #1 in the warm lower valley.
  - OM46 is most robust in the cool C2 (84 % Monte-Carlo Top-3).
  - RT50 is the most weight-robust alternative in C0, C1 and C3.

## Limitations (report in the paper)
1. **MCDM methods agree weakly** (Kendall's W 0.21–0.32). Read the Top-3 as a set; Borda and Copeland disagree on Top-3 membership in 3 clusters.
2. **Entropy weighting is load-bearing.** Tm fitness gets 51–55 % of the weight. With literature-prior weights only, the Top-3 is RT45HC, n-Docosane and OM49.
3. **Physics model:**
   - The 50 kg PCM tank gives a lower solar fraction than a plain tank (−13.7 %).
   - Solar fraction separates the Top-3 by only about 1 percentage point, and rankings change with PCM mass.
   - Supercooling has no effect.
   - The lumped capsule melts faster than CFD.
4. **Physics agreement is partly built in:** it is driven by the shared melting-point criterion.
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
