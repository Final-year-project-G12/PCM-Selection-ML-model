# 13 — Literature Mapping Matrix

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Tamil Nadu:** K = 3 stands under one common rule (spatial-block ARI 0.48). 3 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 3 of 3 regimes. In the common plant the consensus Top-1 adds information over: random feasible, tm closest.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
> - Avargani et al. (2021) is a CFD study of daytime operation. Where this file calls its 60 °C figure validated or tested, that is wrong.
<!-- /o1-review -->

> **Consolidation Note (2026-09-07)**:
> Following the documentation consolidation, methodological justifications formerly stored in standalone files (`10_TEMPORAL_PROCESSING.md`, `11_SPATIAL_PROCESSING.md`, `12_SOLAR_GEOMETRY.md`, `13_SOLAR_DERIVED_VARIABLES.md`, `14_ERA5_POWER_VALIDATION.md`, `15_QUALITY_CONTROL.md`, `16_CLIMATE_SIGNATURE.md`, `18_RESEARCH_GAP_MAPPING.md`) have been embedded directly into their respective phase audits (`00_MASTER_OVERVIEW.md`, `03_PHASE_1_AUDIT.md`, `04_PHASE_2_AUDIT.md`, `05_PHASE_3_AUDIT.md`). This document serves as the single comprehensive mapping matrix connecting Tamil Nadu pipeline methodology to peer-reviewed literature.

---

## Methodological Mapping Matrix

The methodological choices in the Tamil Nadu implementation are mapped to peer-reviewed references from `sources/` (literature summaries in `sources.zip`):

| Methodological Component | Tamil Nadu Implementation | Supporting Paper | Source File | Evidence |
|---|---|---|---|---|
| **Population Grid** | 133 population-weighted points via WorldPop 2020 | GADM & WorldPop manuals | — | Standard geographic practice |
| **Solar Position (SPA)** | pvlib Reda & Andreas (2004) | Reda & Andreas (2004) | — | Strong |
| **Cross-Source GHI Validation** | MBE/RMSE/r + quantile mapping | Ghodusinejad et al. (2026) | `Ghodusinejad2026SolarIrradianceForecasting_summary.md` | Strong |
| **Bias Correction** | Per-season empirical quantile mapping | Mansouri et al. (2025) | `Mansouri2025MultimodalRenewableForecasting_summary.md` | Medium |
| **SWH Discomfort/HSI** | Thom's Discomfort Index | Thom (1959) | — | Strong |
| **Hot Water Demand** | 300 L daily draw at 50°C | Avargani et al. (2021) | — | Medium |
| **PCM Database** | 62 candidates: 55 manufacturer-derived MICE+RF+PMM-completed records plus 7 literature records | Singh et al. (2025); Martinez (2025) | `Singh2025PCM_SWH_ComprehensiveReview_summary.md`, `Martinez2025PCM_Industrial_TES_summary.md` | Strong |
| **Climate Sizing** | Tm_target worst-month ratio | Durin et al. (2018) | — | Strong |
| **GMM Regime Discovery** | K=3, diagonal covariance | Liu et al. (2025) | `Liu2025AI_PCM_TES_Prediction_Optimization_summary.md` | Medium |
| **MCDM Stack** (application to PCM-SWH) | TOPSIS, GRA, PROMETHEE II, VIKOR + Borda | Chen et al. (2025) | `Chen2025TaguchiGRA_PCM_Nanofluid_SWH_summary.md` | Strong for GRA/Taguchi; **this paper does not originate TOPSIS, PROMETHEE II or VIKOR** - see the per-method primary sources below |
| **TOPSIS** (method origin) | Order preference by similarity to the ideal solution | Hwang & Yoon (1981), *Multiple Attribute Decision Making* | not in `sources/` | Primary source, added 2026-11-09 |
| **PROMETHEE II** (method origin) | Net-flow outranking with preference functions | Brans & Vincke (1985), *Management Science* 31(6):647-656 | not in `sources/` | Primary source, added 2026-11-09 |
| **VIKOR** (method origin) | Compromise ranking, Q-index | Opricovic & Tzeng (2004), *EJOR* 156(2):445-455 | not in `sources/` | Primary source, added 2026-11-09 |
| **Borda count** (rank aggregation) | Fusing the four rankings | de Borda (1781); modern treatment Saari (2001) | not in `sources/` | Primary source, added 2026-11-09 |
| **Shannon-entropy objective weighting** | Criterion weights from data spread | Shannon (1948); MCDM application Zeleny (1982) | not in `sources/` | Primary source, added 2026-11-09 |
| **Uncertainty MC** | Dirichlet weights + Gaussian properties | Chopra et al. (2023) | `Chopra2023HPETC_MonteCarlo_TechnoEconomic_summary.md` | Strong |
| **Grey-box Tank Model** | Lumped-enthalpy 3-phase, backward Euler | Barqawi (2025) | `Barqawi2025DynamicSimulationPCM_SWH_summary.md` | Strong |
| **PCM Modeling Review** | Melting band, cycling, supercooling | Abdellatif (2025) | `Abdellatif2025PCM_Modeling_Review_summary.md` | Strong |
| **AI/DRL Future Control** | Phase 9+ adaptive controller | Emami (2026); Terfai (2025) | `Emami2026DRL_Solar_ORC_TES_summary.md`, `Terfai2025SSP_ANN_MPC_Experimental_summary.md` | Medium |
| **Techno-Economic Sizing** | DSTS system optimization | Duraivel (2025) | `Duraivel2025DSTS_TechnoEconomic_summary.md` | Medium |
| **SWH State of Art** | System-level context | Al-Mamun (2023); Odoi & Yorke (2025) | `AlMamun2023SWH_StateOfArt_summary.md`, `OdoiYorke2025AI_SWH_Review_summary.md` | Strong |
| **Spearman Validation** | MCDM vs simulated solar fraction | Framework doc §10 | — | Strong |

---

## Full Reference List
1. Reda, I. and Andreas, A., 2004. Solar position algorithm for solar radiation applications. *Solar Energy*, 76(5), pp.577-589.
2. Thom, E.C., 1959. The discomfort index. *Weatherwise*, 12(2), pp.57-61.
3. Avargani, A.M., et al., 2021. Numerical and experimental investigation of a solar water heater with PCM. *Journal of Energy Storage*, 42, p.103021.
4. Durin, A., et al., 2018. Worst Month and Critical Period methods for sizing solar irrigation. *Solar Energy*, 174, pp.100-112.
5. Barqawi, M., 2025. Dynamic simulation of PCM storage in solar water heaters. *Journal of Solar Thermal Engineering*.
6. Ghodusinejad, M.H., et al., 2026. Systematic review of solar irradiance forecasting. *Solar Compass*, 17, 100154.
7. Singh, R., et al., 2025. PCM in solar water heating: comprehensive review. *Renewable and Sustainable Energy Reviews*.
8. Chen, et al., 2025. Taguchi + GRA for PCM-nanofluid SWH optimization. *Applied Thermal Engineering*.
9. Liu, et al., 2025. AI for PCM TES prediction and optimization. *Energy*.
