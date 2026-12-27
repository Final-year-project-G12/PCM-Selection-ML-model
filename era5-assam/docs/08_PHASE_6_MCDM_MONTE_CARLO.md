# 08 — Phase 6: MCDM Ranking and Monte-Carlo Stability

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Assam:** K = 4 stands under one common rule (spatial-block ARI 0.49). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

**Script:** `08_mcdm_ranking.py`, the unified Rajasthan / Tamil Nadu engine. Runtime is about 11 minutes.

## Method
- **Criteria** (8 plus derived):
  - Tm fitness against `Tm_target_capped_C`
  - latent heat
  - volumetric latent heat
  - thermal conductivity
  - cycling
  - supercooling (inverse)
  - corrosion
  - cost: always missing in the database, so its weight collapses
- **Weights:**
  - Literature-prior (Table 13 indicative): Tm 0.24, L 0.20, ρL 0.12, k 0.13, cycling 0.11, supercooling 0.08, corrosion 0.06, cost 0.06.
  - Entropy weights are computed per cluster.
  - Final weights blend the two with λ = 0.5.
- **Methods:** TOPSIS, GRA, PROMETHEE II and VIKOR, combined into a Borda consensus rank (Copeland reported alongside).
- **Monte Carlo:** 5000 Dirichlet weight draws (concentration 25, about ±20 % variation), giving Top-3 inclusion %, Top-1 retention % and rank-reversal frequency.

## Results
| Cluster | Survivors | Consensus Top-3 | MC Top-3 % (of the three) | Kendall's W | Borda / Copeland agree on Top-3 |
|---|---|---|---|---|---|
| 0 | 13 | savE OM46, savE OM49, n-Tricosane | 62.5 / 20.9 / 16.5 | 0.303 | no |
| 1 | 13 | savE OM49, savE OM46, n-Tricosane | 27.4 / 59.9 / 17.9 | 0.319 | no |
| 2 | 10 | savE OM46, savE OM49, n-Tricosane | 83.6 / 45.7 / 38.8 | 0.212 | yes |
| 3 | 13 | savE OM46, savE OM49, n-Tricosane | 62.7 / 21.1 / 17.0 | 0.299 | no |

- **Most Monte-Carlo-robust candidate overall:**
  - RT50 in C0, C1 and C3 (72–74 % Top-3), although it is consensus #4;
  - OM46 in C2 (84 %), where RT50 is not feasible.
- **The methods agree weakly.** W < 0.6 in all clusters ("ambiguous" by the plan threshold), so the Top-3 should be read as a set, not an order. The canonical GRA step lacks a normalisation step (`gra()` in `08_mcdm_ranking.py`). In the audit copy with it fixed, the design (a) Top-1 is savE OM49 in C0, C1 and C3 and savE OM46 in C2; the canonical files are unchanged.
- **Entropy weighting is load-bearing.**
  - Melting-point fitness gets 51–55 % of the entropy weight (flagged above the 40 % threshold).
  - With literature-prior weights only (λ = 0), the Top-3 becomes RT45HC, n-Docosane and savE OM49.
  - The λ = 0.5 shortlist depends on that choice; report both.

**Outputs:** `mcdm_full_rankings.csv`, `mcdm_topk_by_cluster.csv`, `monte_carlo_stability.csv`, `mcdm_method_agreement.csv`.

**Figures:**
- `objective1/07_bump_chart_ranks_cluster_{0..3}`, `08_method_rank_correlation_heatmap`, `09_monte_carlo_top3_probability`, `10_rank_reversal_violin_bar`
- `PLOTSV2/verify_ranking/` (6)
- `comparison/03, 04, 08`
- `qc/qc_montecarlo_inclusion.html`
