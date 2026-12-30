# 07 — Phase 5: PCM Database and 8-Constraint Feasibility

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Assam current results](../../docs/assam/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Script:** `07_feasibility_filter.py`. This is the Rajasthan engine as already ported for Assam, with the documented Assam window-anchor decision. **Database:** 62 candidates (55 manufacturer + 7 literature), `PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv`.

## Constraints
| # | Constraint |
|---|---|
| 1 | Melting window, anchored on the charging-feasible target `Tm_target_capped_C` (Assam decision; the `--anchor nominal` run is the Rajasthan / TN sensitivity) |
| 2 | Absolute Tm band |
| 3 | Latent-heat floor L ≥ κ × L_required |
| 4 | Cycling stability |
| 5 | Supercooling |
| 6 | Charging feasibility Tm ≤ `Tm_target_capped_C` |
| 7 | Corrosion veto (humid-site salt hydrates) |
| 8 | Safety flags (reported, not excluding) |

## Results
- **At fixed κ = 0.7** (diagnostic baseline): **0 survivors in every cluster**, even after the window is widened by up to ±8 K. The latent-heat floor (0.7 × 376–406 ≈ 263–284 kJ/kg) exceeds every candidate's latent heat (maximum about 250 kJ/kg in the 44–50 °C range).
- **At calibrated κ** (the usable result): κ = 0.4 in all clusters (status in_band).

| Cluster | L_required (kJ/kg) | Floor 0.4 × L | Survivors | Fails by constraint (of 62) |
|---|---|---|---|---|
| 0 | 381 | 152 | 13 | c6 48, c1 8, c3 4, c2 1 |
| 1 | 376 | 151 | 13 | c6 48, c1 7, c3 4, c2 1 |
| 2 | 406 | 162 | **10** | c6 48, c1 9, c3 8, c2 1 |
| 3 | 393 | 157 | 13 | c6 48, c1 8, c3 4, c2 1 |

A PCM can fail several constraints, so the counts overlap.

- **Charging feasibility (c6) is the binding constraint:** 48 of 62 candidates melt above the about 49.4 °C ceiling.
- **Survivors in clusters 0, 1 and 3** (13 each):
  - Rubitherm: RT44HC, RT45HC, RT47, RT50
  - savE: OM42, OM46, OM49
  - paraffins: n-Docosane, n-Tricosane, C22H46
  - fatty acids: lauric acid, myristic–palmitic eutectic
  - paraffin / expanded-graphite composite (85.56 %)
- **Cluster 2** (coolest, L_required 406 kJ/kg) loses RT47, RT50 and the paraffin/EG composite. Each has L ≈ 160 kJ/kg, below its 162 kJ/kg floor.
- **Nominal-anchor sensitivity** (Rajasthan / TN window): 11 / 11 / 8 / 11 survivors (`*_nominal_anchor.csv`).
- **Mains-rule sensitivity** (reference T_mains = Ta − 2, L_required 326–356): κ calibrates to 0.5, with 10 / 10 / 8 / 9 survivors (37 vs 49). Figure: `data/plots/comparison/phase5_lrequired_before_after/lrequired_before_after.html`.

**Outputs**
- `feasibility_survivors_by_cluster.csv` (κ = 0.7)
- `…_kappa_calibrated.csv` (the result)
- the two `_nominal_anchor` files

**Figures:** `data/plots/objective1/03–06*`, `PLOTSV2/verify_feasibility/` (6).
