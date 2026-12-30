# 01 — Project Context

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Tamil Nadu current results](../../docs/tamilnadu/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

## Identity
"OBJECTIVE 1 — IMPLEMENTATION PLAN," Climate-Region-Aware PCM Recommendation Framework, Version 3.0, Group 12, B.Tech CSE Final Year, Amrita School of Engineering. Governing document: `Objective1_PCM_Climate_Framework_Plan_v3.docx`.

## Focus: Tamil Nadu
Section 1.3 names Tamil Nadu as the coastal tropical archetype. Tamil Nadu exhibits:
1. A coastal tropical belt with high temperatures and high relative humidity.
2. An interior semi-arid dry zone (e.g., Coimbatore/Tiruppur plains).
3. A high-relief montane climate (e.g., Nilgiris hills: Ooty/Coonoor), which represents a cold temperate microclimate.
4. An out-of-phase monsoon cycle (heavy rain during the North-East monsoon in Oct-Dec, whereas most of India receives rain during the South-West monsoon in Jun-Sep).

This climatic diversity makes Tamil Nadu an ideal candidate for testing climate-adaptive PCM selection. Unlike Rajasthan (which is mostly arid/semi-arid), Tamil Nadu has high spatial humidity gradients and a distinct seasonal cycle.

## Scope and Deliverables (D1–D8)
Objective 1 covers the entire recommendation pipeline:
- **D1 (Validated Climate Dataset)**: ERA5 vs NASA POWER combined.
- **D2 (Climate Signature)**: Tier-1 sun-event and Tier-2 daily-integral features.
- **D3 (Climate Regimes)**: GMM-discovered spatial and seasonal clusters.
- **D4 (Feasibility Pool)**: Physically screened PCM database.
- **D5 (MCDM Rankings)**: Multi-method consensus ranks.
- **D6 (Physics-Validated Rankings)**: Simulation-verified performance.
- **D7 (Recommendation Cards)**: Regime summary cards.
- **D8 (Methodology Report)**: Thesis-ready documentation.

## Novelty Positions (N1–N6)
1. **N1**: Discovered regimes (GMM) rather than arbitrary administrative/geographical zones.
2. **N2**: Two-tier signature (sun-event + daily-integral) rather than single monthly temperatures.
3. **N3**: Corrected 42–70°C SWH-specific melting band rather than the common 18–28°C building-comfort band.
4. **N4**: Four-method MCDM consensus reporting (TOPSIS, GRA, PROMETHEE II, VIKOR) rather than a single method.
5. **N5**: Falsifiable physics-based validation rather than self-referential MCDM ranks.
6. **N6**: Population-weighted sampling rather than uniform spatial grids.

## Literature Support
| Topic | Reference | Source |
|---|---|---|
| Tamil Nadu climate diversity | Singh et al. (2025) — SWH regional context | `sources/Singh2025PCM_SWH_ComprehensiveReview_summary.md` |
| PCM-SWH system scope | Al-Mamun (2023) state of art | `sources/AlMamun2023SWH_StateOfArt_summary.md` |
| AI for SWH optimization | Odoi & Yorke (2025) | `sources/OdoiYorke2025AI_SWH_Review_summary.md` |
| Framework deliverables D1–D8 | Objective1_PCM_Climate_Framework_Plan_v3.docx | — |
