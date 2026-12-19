# Assam — Phase 8 Recommendation Cards

Pure aggregation of Phase 4 (cluster_profile_cards_assam.md), Phase 6 (mcdm_full_rankings.csv), and Phase 7 (physics_validation_assam.csv) — no new PCM-selection decisions made here. Cross-phase cluster-identity precondition PASSED (fingerprint 3294_4_1797702130.881; medoid cross-check on all 4 clusters) — see this script's own console log for the full check.

## Cross-cluster summary

| Cluster | #1 pick | Borda score | MC Top-3 incl. % | Spearman rho (vs Borda) | Caveats |
|---|---|---|---|---|---|
| 0 | savE® OM46† | 35.00 | 62.5% | 0.802 | W<0.6 |
| 1 | savE® OM49† | 35.00 | 27.4% | 0.916 | W<0.6 |
| 2 | savE® OM46† | 25.00 | 83.6% | 0.863 | W<0.6 |
| 3 | savE® OM46† | 35.00 | 62.7% | 0.885 | W<0.6 |

† see this cluster's own card below (Caveats section) before quoting this row on its own — this table intentionally carries only a pointer, not the full caveat text, so it stays scannable; the full text is one section away, not three.


---

## Cluster 0

### 1. Cluster identity

- **Cluster ID:** 0
- **Medoid point:** ASP_0062 — KarbiAnglong, Assam (lat/lon 26.125, 93.125)
- **Member point count:** 21
- **State distribution:** Assam: 100.0%
- **Total population covered:** 7,582,841
- **Mean maximum membership probability:** 1.0000

### 2. Climate signature (population-weighted mean +/- std, from cluster_profile_cards_assam.md — not recomputed)

| Index | Mean | Std |
|---|---|---|
| Ta_mean | 25.681 | 0.626 |
| Ta_p95 | 30.884 | 0.727 |
| Ta_p05 | 18.791 | 0.592 |
| T_sunrise_mean | 21.909 | 0.521 |
| T_noon_mean | 28.193 | 0.734 |
| T_sunset_mean | 26.942 | 0.701 |
| diurnal_gradient | 6.285 | 0.404 |
| GHI_noon_mean | 644.291 | 19.090 |
| GHI_sunset_mean | 22.362 | 3.204 |
| GHI_daily_kWh | 4.432 | 0.120 |
| kt_noon_mean | 0.763 | 0.014 |
| kt_noon_std | 0.217 | 0.013 |
| kt_daily_mean | 0.772 | 0.019 |
| kt_daily_std | 0.202 | 0.001 |
| SAI | 0.772 | 0.019 |
| cloudy_frac | 0.026 | 0.002 |
| CCI | 0.369 | 0.026 |
| HDD18 | 98.376 | 41.415 |
| CDD24 | 690.521 | 166.265 |
| DTR_true | 9.790 | 0.842 |
| RH_sunrise_mean | 91.066 | 1.607 |
| HSI_sunrise | 21.545 | 0.511 |
| wind_noon_mean | 1.333 | 0.158 |
| wind_sunset_mean | 1.273 | 0.149 |
| daylength_mean | 12.155 | 0.002 |
| daylength_amplitude | 1.595 | 0.066 |
| seasonality | 0.089 | 0.008 |
| monsoon_index | 1.021 | 0.018 |

*Auto-generated physical description (Phase 4, review before publishing):* Hot, arid/low-monsoon, erratic solar resource, short low-clearness runs.

### 3. Derived targets

- **Tm_target_C:** 56.0 C — assumes an **INDIRECT** system configuration (T_delivery=50C + heat-exchanger approach dT=6C, per 04_climate_signature_assam.py's TM_TARGET_C definition, Objective1_PCM_Climate_Framework_Plan_v3 Section 6.3).
- **Tm_target_capped_C:** 49.4 C (poor-insolation-month achievable ceiling, worst-calendar-month clearness-derived — differs from the base target above).
- **L_required_kJ_per_kg:** 381 kJ/kg (CEILING, not an achievability bar — see 04_climate_signature_assam.py's docstring).
- **Dominant constraint driving the Top-1 pick:** melting-point fitness (from the criterion-contribution decomposition — see each Top-3 candidate's 'Criterion contributions' line under Rank 1/2/3 -> item 6, below).

### 4. Candidates screened

- **Entered Phase 5's filter:** 62
- **Survived at fixed kappa=0.7 (primary/diagnostic run):** 0
- **Survived at calibrated kappa=0.4 (status=in_band, the pool Phase 6/7/8 actually rank/simulate/report):** 13  (candidate_pool_status: **healthy**)
- **Melting-window relaxation:** widened +/-8K (4 relaxation round(s))
- **Exclusion breakdown (fixed kappa=0.7 run, 62 candidates evaluated):**
    - c1 melting window: 8 excluded
    - c2 absolute band [42,70C]: 1 excluded
    - c3 latent heat floor (kappa=0.7): 62 excluded
    - c4 cycling (>=300): 0 excluded, 7 flagged unreported (not excluded)
    - c5 supercooling (<=8K): 0 excluded, 7 flagged unknown (not excluded)
    - c6 charging feasibility (Tm<=Tm_target_capped): 48 excluded
    - c7 corrosion veto: 0 excluded
    - c8 safety exclusion: 0 excluded

### 5-6. Rank 1 / 2 / 3, with per-candidate criterion contributions (item 6)

**[FLAG] Borda and Copeland DISAGREE on Top-3 membership for this cluster** — Borda Top-3: ['savE® OM46', 'savE® OM49', 'n-Tricosane (C23)']; Copeland Top-3: ['RT50', 'savE® OM46', 'savE® OM49']. Both reported below/in the summary rather than picking one silently.

**#1 — savE® OM46** (Pluss Advanced Technologies, Organic)
- Tm=47.0 C, L=177 kJ/kg, k=0.350 W/m.K
- Consensus Borda score: **35.00**  |  Copeland score: **9**  |  Per-method rank: TOPSIS=2, PROMETHEE-II=3, VIKOR=1, GRA=11
- Monte Carlo Top-3 inclusion probability: **62.5%** (Top-1 retention: 26.8%)
- **Criterion contributions:** savE® OM46 ranked #1 driven primarily by melting-point fitness (+0.02) and thermal conductivity (+0.01), partially offset by below-peer supercooling (inverse) (-0.02).
- **Simulated performance (Phase 7):** annual solar fraction 74.8%, 1700 hours/year meeting delivery temp

**#2 — savE® OM49** (Pluss Advanced Technologies, Organic)
- Tm=49.0 C, L=224 kJ/kg, k=0.208 W/m.K
- Consensus Borda score: **34.00**  |  Copeland score: **9**  |  Per-method rank: TOPSIS=5, PROMETHEE-II=2, VIKOR=2, GRA=9
- Monte Carlo Top-3 inclusion probability: **20.9%** (Top-1 retention: 4.4%)
- **Criterion contributions:** savE® OM49 ranked #2 driven primarily by melting-point fitness (+0.21) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.05).
- **Simulated performance (Phase 7):** annual solar fraction 75.3%, 1638 hours/year meeting delivery temp

**#3 — n-Tricosane (C23)** (Literature, Organic n-alkane)
- Tm=47.5 C, L=232 kJ/kg, k=0.209 W/m.K
- Consensus Borda score: **31.00**  |  Copeland score: **5**  |  Per-method rank: TOPSIS=4, PROMETHEE-II=7, VIKOR=4, GRA=6
- Monte Carlo Top-3 inclusion probability: **16.5%** (Top-1 retention: 3.6%)
- **Criterion contributions:** n-Tricosane (C23) ranked #3 driven primarily by melting-point fitness (+0.06) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.03).
- **Simulated performance (Phase 7):** annual solar fraction 75.4%, 1568 hours/year meeting delivery temp

### 7. Physics validation context

- **Spearman rho (MCDM Borda rank vs. simulated solar-fraction rank):** 0.802 (Copeland-vs-simulation rho=0.821, reported alongside Borda since they disagreed on Top-3)
- **Context for this rho — read together, not the bare number alone:** n=13 candidates, Kendall's W=0.3029 (ambiguous, BELOW the 0.6 ambiguous threshold), candidate_pool_status=healthy.
- **This cluster's rho is PROVISIONAL pending the Phase 5/6 candidate-pool expansion** — with W<0.6 and/or an undersized pool, a low rho here may reflect the MCDM ranking's own pre-existing instability rather than a genuine physics/MCDM disagreement; see physics_validation_summary_assam.txt for the full caveat-aware interpretation.
- **Physics-validation band: STRONG** (rho>0.8, strong validation).

### 8. Caveats

- **Imputed/unmeasured property in Top-3 candidate savE® OM46:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate savE® OM49:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate n-Tricosane (C23):** solid density, liquid density, solid specific heat, liquid specific heat, solid thermal conductivity, liquid thermal conductivity, thermal conductivity, cycling-stability count, flammability rating.
- **Feasibility window was relaxed** by +/-8K (4 round(s)) for this cluster, AND the latent-heat floor was calibrated down from kappa=0.7 to kappa=0.4 (status=in_band) — this Top-3 would not exist under the fixed-kappa=0.7 diagnostic run (0 survivors there).
- **Kendall's W = 0.3029, BELOW the 0.6 ambiguous-agreement threshold** (plan doc Section 9.5) — the four MCDM methods did not strongly agree with each other for this cluster's candidate pool.

---

## Cluster 1

### 1. Cluster identity

- **Cluster ID:** 1
- **Medoid point:** ASP_0005 — Barpeta, Assam (lat/lon 26.375, 91.125)
- **Member point count:** 30
- **State distribution:** Assam: 100.0%
- **Total population covered:** 14,482,605
- **Mean maximum membership probability:** 1.0000

### 2. Climate signature (population-weighted mean +/- std, from cluster_profile_cards_assam.md — not recomputed)

| Index | Mean | Std |
|---|---|---|
| Ta_mean | 26.032 | 0.244 |
| Ta_p95 | 31.358 | 0.255 |
| Ta_p05 | 18.693 | 0.293 |
| T_sunrise_mean | 22.326 | 0.408 |
| T_noon_mean | 28.632 | 0.241 |
| T_sunset_mean | 27.137 | 0.235 |
| diurnal_gradient | 6.306 | 0.338 |
| GHI_noon_mean | 624.476 | 16.734 |
| GHI_sunset_mean | 24.378 | 3.725 |
| GHI_daily_kWh | 4.258 | 0.074 |
| kt_noon_mean | 0.751 | 0.019 |
| kt_noon_std | 0.217 | 0.013 |
| kt_daily_mean | 0.773 | 0.009 |
| kt_daily_std | 0.201 | 0.005 |
| SAI | 0.773 | 0.009 |
| cloudy_frac | 0.028 | 0.005 |
| CCI | 0.457 | 0.016 |
| HDD18 | 94.610 | 31.415 |
| CDD24 | 818.706 | 102.823 |
| DTR_true | 9.165 | 0.840 |
| RH_sunrise_mean | 89.509 | 2.719 |
| HSI_sunrise | 21.879 | 0.477 |
| wind_noon_mean | 1.928 | 0.268 |
| wind_sunset_mean | 1.582 | 0.145 |
| daylength_mean | 12.157 | 0.000 |
| daylength_amplitude | 1.645 | 0.015 |
| seasonality | 0.107 | 0.010 |
| monsoon_index | 1.029 | 0.019 |

*Auto-generated physical description (Phase 4, review before publishing):* Hot, arid/low-monsoon, steady solar resource, long low-clearness runs (high autonomy demand).

### 3. Derived targets

- **Tm_target_C:** 56.0 C — assumes an **INDIRECT** system configuration (T_delivery=50C + heat-exchanger approach dT=6C, per 04_climate_signature_assam.py's TM_TARGET_C definition, Objective1_PCM_Climate_Framework_Plan_v3 Section 6.3).
- **Tm_target_capped_C:** 49.8 C (poor-insolation-month achievable ceiling, worst-calendar-month clearness-derived — differs from the base target above).
- **L_required_kJ_per_kg:** 376 kJ/kg (CEILING, not an achievability bar — see 04_climate_signature_assam.py's docstring).
- **Dominant constraint driving the Top-1 pick:** melting-point fitness (from the criterion-contribution decomposition — see each Top-3 candidate's 'Criterion contributions' line under Rank 1/2/3 -> item 6, below).

### 4. Candidates screened

- **Entered Phase 5's filter:** 62
- **Survived at fixed kappa=0.7 (primary/diagnostic run):** 0
- **Survived at calibrated kappa=0.4 (status=in_band, the pool Phase 6/7/8 actually rank/simulate/report):** 13  (candidate_pool_status: **healthy**)
- **Melting-window relaxation:** widened +/-8K (4 relaxation round(s))
- **Exclusion breakdown (fixed kappa=0.7 run, 62 candidates evaluated):**
    - c1 melting window: 7 excluded
    - c2 absolute band [42,70C]: 1 excluded
    - c3 latent heat floor (kappa=0.7): 62 excluded
    - c4 cycling (>=300): 0 excluded, 7 flagged unreported (not excluded)
    - c5 supercooling (<=8K): 0 excluded, 7 flagged unknown (not excluded)
    - c6 charging feasibility (Tm<=Tm_target_capped): 48 excluded
    - c7 corrosion veto: 0 excluded
    - c8 safety exclusion: 0 excluded

### 5-6. Rank 1 / 2 / 3, with per-candidate criterion contributions (item 6)

**[FLAG] Borda and Copeland DISAGREE on Top-3 membership for this cluster** — Borda Top-3: ['savE® OM49', 'savE® OM46', 'n-Tricosane (C23)']; Copeland Top-3: ['RT50', 'savE® OM46', 'savE® OM49']. Both reported below/in the summary rather than picking one silently.

**#1 — savE® OM49** (Pluss Advanced Technologies, Organic)
- Tm=49.0 C, L=224 kJ/kg, k=0.208 W/m.K
- Consensus Borda score: **35.00**  |  Copeland score: **10**  |  Per-method rank: TOPSIS=5, PROMETHEE-II=2, VIKOR=2, GRA=8
- Monte Carlo Top-3 inclusion probability: **27.4%** (Top-1 retention: 6.3%)
- **Criterion contributions:** savE® OM49 ranked #1 driven primarily by melting-point fitness (+0.21) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.05).
- **Simulated performance (Phase 7):** annual solar fraction 73.5%, 1586 hours/year meeting delivery temp

**#2 — savE® OM46** (Pluss Advanced Technologies, Organic)
- Tm=47.0 C, L=177 kJ/kg, k=0.350 W/m.K
- Consensus Borda score: **34.00**  |  Copeland score: **9**  |  Per-method rank: TOPSIS=3, PROMETHEE-II=3, VIKOR=1, GRA=11
- Monte Carlo Top-3 inclusion probability: **59.9%** (Top-1 retention: 25.3%)
- **Criterion contributions:** savE® OM46 ranked #2 driven primarily by melting-point fitness (+0.02) and thermal conductivity (+0.01), partially offset by below-peer supercooling (inverse) (-0.02).
- **Simulated performance (Phase 7):** annual solar fraction 72.6%, 1589 hours/year meeting delivery temp

**#3 — n-Tricosane (C23)** (Literature, Organic n-alkane)
- Tm=47.5 C, L=232 kJ/kg, k=0.209 W/m.K
- Consensus Borda score: **32.00**  |  Copeland score: **6**  |  Per-method rank: TOPSIS=4, PROMETHEE-II=7, VIKOR=3, GRA=6
- Monte Carlo Top-3 inclusion probability: **17.9%** (Top-1 retention: 3.2%)
- **Criterion contributions:** n-Tricosane (C23) ranked #3 driven primarily by melting-point fitness (+0.06) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.03).
- **Simulated performance (Phase 7):** annual solar fraction 72.8%, 1471 hours/year meeting delivery temp

### 7. Physics validation context

- **Spearman rho (MCDM Borda rank vs. simulated solar-fraction rank):** 0.916 (Copeland-vs-simulation rho=0.906, reported alongside Borda since they disagreed on Top-3)
- **Context for this rho — read together, not the bare number alone:** n=13 candidates, Kendall's W=0.3187 (ambiguous, BELOW the 0.6 ambiguous threshold), candidate_pool_status=healthy.
- **This cluster's rho is PROVISIONAL pending the Phase 5/6 candidate-pool expansion** — with W<0.6 and/or an undersized pool, a low rho here may reflect the MCDM ranking's own pre-existing instability rather than a genuine physics/MCDM disagreement; see physics_validation_summary_assam.txt for the full caveat-aware interpretation.
- **Physics-validation band: STRONG** (rho>0.8, strong validation).

### 8. Caveats

- **Imputed/unmeasured property in Top-3 candidate savE® OM49:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate savE® OM46:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate n-Tricosane (C23):** solid density, liquid density, solid specific heat, liquid specific heat, solid thermal conductivity, liquid thermal conductivity, thermal conductivity, cycling-stability count, flammability rating.
- **Feasibility window was relaxed** by +/-8K (4 round(s)) for this cluster, AND the latent-heat floor was calibrated down from kappa=0.7 to kappa=0.4 (status=in_band) — this Top-3 would not exist under the fixed-kappa=0.7 diagnostic run (0 survivors there).
- **Kendall's W = 0.3187, BELOW the 0.6 ambiguous-agreement threshold** (plan doc Section 9.5) — the four MCDM methods did not strongly agree with each other for this cluster's candidate pool.

---

## Cluster 2

### 1. Cluster identity

- **Cluster ID:** 2
- **Medoid point:** ASP_0039 — Baksa, Assam (lat/lon 26.625, 91.125)
- **Member point count:** 16
- **State distribution:** Assam: 100.0%
- **Total population covered:** 4,705,144
- **Mean maximum membership probability:** 1.0000

### 2. Climate signature (population-weighted mean +/- std, from cluster_profile_cards_assam.md — not recomputed)

| Index | Mean | Std |
|---|---|---|
| Ta_mean | 23.655 | 1.073 |
| Ta_p95 | 29.126 | 1.041 |
| Ta_p05 | 16.506 | 1.064 |
| T_sunrise_mean | 19.868 | 1.038 |
| T_noon_mean | 26.307 | 1.068 |
| T_sunset_mean | 24.790 | 1.171 |
| diurnal_gradient | 6.440 | 0.449 |
| GHI_noon_mean | 591.869 | 18.553 |
| GHI_sunset_mean | 21.539 | 2.560 |
| GHI_daily_kWh | 4.276 | 0.061 |
| kt_noon_mean | 0.707 | 0.022 |
| kt_noon_std | 0.210 | 0.008 |
| kt_daily_mean | 0.771 | 0.006 |
| kt_daily_std | 0.201 | 0.004 |
| SAI | 0.771 | 0.006 |
| cloudy_frac | 0.027 | 0.005 |
| CCI | 0.441 | 0.036 |
| HDD18 | 124.945 | 108.327 |
| CDD24 | 723.795 | 257.727 |
| DTR_true | 8.579 | 0.363 |
| RH_sunrise_mean | 85.763 | 2.204 |
| HSI_sunrise | 19.444 | 0.947 |
| wind_noon_mean | 1.542 | 0.140 |
| wind_sunset_mean | 1.007 | 0.084 |
| daylength_mean | 12.158 | 0.000 |
| daylength_amplitude | 1.676 | 0.009 |
| seasonality | 0.101 | 0.012 |
| monsoon_index | 1.034 | 0.015 |

*Auto-generated physical description (Phase 4, review before publishing):* Cooler, monsoon-influenced, steady solar resource, long low-clearness runs (high autonomy demand).

### 3. Derived targets

- **Tm_target_C:** 56.0 C — assumes an **INDIRECT** system configuration (T_delivery=50C + heat-exchanger approach dT=6C, per 04_climate_signature_assam.py's TM_TARGET_C definition, Objective1_PCM_Climate_Framework_Plan_v3 Section 6.3).
- **Tm_target_capped_C:** 49.4 C (poor-insolation-month achievable ceiling, worst-calendar-month clearness-derived — differs from the base target above).
- **L_required_kJ_per_kg:** 406 kJ/kg (CEILING, not an achievability bar — see 04_climate_signature_assam.py's docstring).
- **Dominant constraint driving the Top-1 pick:** melting-point fitness (from the criterion-contribution decomposition — see each Top-3 candidate's 'Criterion contributions' line under Rank 1/2/3 -> item 6, below).

### 4. Candidates screened

- **Entered Phase 5's filter:** 62
- **Survived at fixed kappa=0.7 (primary/diagnostic run):** 0
- **Survived at calibrated kappa=0.4 (status=in_band, the pool Phase 6/7/8 actually rank/simulate/report):** 10  (candidate_pool_status: **healthy**)
- **Melting-window relaxation:** widened +/-8K (4 relaxation round(s))
- **Exclusion breakdown (fixed kappa=0.7 run, 62 candidates evaluated):**
    - c1 melting window: 9 excluded
    - c2 absolute band [42,70C]: 1 excluded
    - c3 latent heat floor (kappa=0.7): 62 excluded
    - c4 cycling (>=300): 0 excluded, 7 flagged unreported (not excluded)
    - c5 supercooling (<=8K): 0 excluded, 7 flagged unknown (not excluded)
    - c6 charging feasibility (Tm<=Tm_target_capped): 48 excluded
    - c7 corrosion veto: 0 excluded
    - c8 safety exclusion: 0 excluded

### 5-6. Rank 1 / 2 / 3, with per-candidate criterion contributions (item 6)

**#1 — savE® OM46** (Pluss Advanced Technologies, Organic)
- Tm=47.0 C, L=177 kJ/kg, k=0.350 W/m.K
- Consensus Borda score: **25.00**  |  Copeland score: **7**  |  Per-method rank: TOPSIS=1, PROMETHEE-II=3, VIKOR=1, GRA=10
- Monte Carlo Top-3 inclusion probability: **83.6%** (Top-1 retention: 52.2%)
- **Criterion contributions:** savE® OM46 ranked #1 driven primarily by melting-point fitness (+0.06) and thermal conductivity (+0.01), partially offset by below-peer supercooling (inverse) (-0.02).
- **Simulated performance (Phase 7):** annual solar fraction 72.6%, 1589 hours/year meeting delivery temp

**#2 — savE® OM49** (Pluss Advanced Technologies, Organic)
- Tm=49.0 C, L=224 kJ/kg, k=0.208 W/m.K
- Consensus Borda score: **23.00**  |  Copeland score: **5**  |  Per-method rank: TOPSIS=3, PROMETHEE-II=2, VIKOR=3, GRA=9
- Monte Carlo Top-3 inclusion probability: **45.7%** (Top-1 retention: 12.1%)
- **Criterion contributions:** savE® OM49 ranked #2 driven primarily by melting-point fitness (+0.33) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.06).
- **Simulated performance (Phase 7):** annual solar fraction 73.5%, 1586 hours/year meeting delivery temp

**#3 — n-Tricosane (C23)** (Literature, Organic n-alkane)
- Tm=47.5 C, L=232 kJ/kg, k=0.209 W/m.K
- Consensus Borda score: **22.00**  |  Copeland score: **4**  |  Per-method rank: TOPSIS=2, PROMETHEE-II=5, VIKOR=4, GRA=7
- Monte Carlo Top-3 inclusion probability: **38.8%** (Top-1 retention: 9.7%)
- **Criterion contributions:** n-Tricosane (C23) ranked #3 driven primarily by melting-point fitness (+0.11) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.04).
- **Simulated performance (Phase 7):** annual solar fraction 72.8%, 1471 hours/year meeting delivery temp

### 7. Physics validation context

- **Spearman rho (MCDM Borda rank vs. simulated solar-fraction rank):** 0.863
- **Context for this rho — read together, not the bare number alone:** n=10 candidates, Kendall's W=0.2121 (ambiguous, BELOW the 0.6 ambiguous threshold), candidate_pool_status=healthy.
- **This cluster's rho is PROVISIONAL pending the Phase 5/6 candidate-pool expansion** — with W<0.6 and/or an undersized pool, a low rho here may reflect the MCDM ranking's own pre-existing instability rather than a genuine physics/MCDM disagreement; see physics_validation_summary_assam.txt for the full caveat-aware interpretation.
- **Physics-validation band: STRONG** (rho>0.8, strong validation).

### 8. Caveats

- **Imputed/unmeasured property in Top-3 candidate savE® OM46:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate savE® OM49:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate n-Tricosane (C23):** solid density, liquid density, solid specific heat, liquid specific heat, solid thermal conductivity, liquid thermal conductivity, thermal conductivity, cycling-stability count, flammability rating.
- **Feasibility window was relaxed** by +/-8K (4 round(s)) for this cluster, AND the latent-heat floor was calibrated down from kappa=0.7 to kappa=0.4 (status=in_band) — this Top-3 would not exist under the fixed-kappa=0.7 diagnostic run (0 survivors there).
- **Kendall's W = 0.2121, BELOW the 0.6 ambiguous-agreement threshold** (plan doc Section 9.5) — the four MCDM methods did not strongly agree with each other for this cluster's candidate pool.

---

## Cluster 3

### 1. Cluster identity

- **Cluster ID:** 3
- **Medoid point:** ASP_0045 — Dibrugarh, Assam (lat/lon 27.375, 94.875)
- **Member point count:** 13
- **State distribution:** Assam: 100.0%
- **Total population covered:** 3,983,603
- **Mean maximum membership probability:** 1.0000

### 2. Climate signature (population-weighted mean +/- std, from cluster_profile_cards_assam.md — not recomputed)

| Index | Mean | Std |
|---|---|---|
| Ta_mean | 24.716 | 1.397 |
| Ta_p95 | 30.923 | 1.459 |
| Ta_p05 | 17.873 | 1.337 |
| T_sunrise_mean | 21.118 | 1.293 |
| T_noon_mean | 26.946 | 1.294 |
| T_sunset_mean | 26.082 | 1.612 |
| diurnal_gradient | 5.828 | 0.186 |
| GHI_noon_mean | 605.543 | 18.877 |
| GHI_sunset_mean | 18.332 | 1.486 |
| GHI_daily_kWh | 3.961 | 0.166 |
| kt_noon_mean | 0.734 | 0.024 |
| kt_noon_std | 0.235 | 0.011 |
| kt_daily_mean | 0.696 | 0.027 |
| kt_daily_std | 0.238 | 0.004 |
| SAI | 0.696 | 0.027 |
| cloudy_frac | 0.070 | 0.005 |
| CCI | 0.329 | 0.005 |
| HDD18 | 101.340 | 56.304 |
| CDD24 | 760.818 | 191.930 |
| DTR_true | 9.358 | 1.034 |
| RH_sunrise_mean | 91.571 | 0.929 |
| HSI_sunrise | 20.814 | 1.242 |
| wind_noon_mean | 1.237 | 0.113 |
| wind_sunset_mean | 1.131 | 0.170 |
| daylength_mean | 12.159 | 0.000 |
| daylength_amplitude | 1.723 | 0.014 |
| seasonality | 0.076 | 0.004 |
| monsoon_index | 1.060 | 0.004 |

*Auto-generated physical description (Phase 4, review before publishing):* Cooler, monsoon-influenced, erratic solar resource, short low-clearness runs.

### 3. Derived targets

- **Tm_target_C:** 56.0 C — assumes an **INDIRECT** system configuration (T_delivery=50C + heat-exchanger approach dT=6C, per 04_climate_signature_assam.py's TM_TARGET_C definition, Objective1_PCM_Climate_Framework_Plan_v3 Section 6.3).
- **Tm_target_capped_C:** 49.4 C (poor-insolation-month achievable ceiling, worst-calendar-month clearness-derived — differs from the base target above).
- **L_required_kJ_per_kg:** 393 kJ/kg (CEILING, not an achievability bar — see 04_climate_signature_assam.py's docstring).
- **Dominant constraint driving the Top-1 pick:** melting-point fitness (from the criterion-contribution decomposition — see each Top-3 candidate's 'Criterion contributions' line under Rank 1/2/3 -> item 6, below).

### 4. Candidates screened

- **Entered Phase 5's filter:** 62
- **Survived at fixed kappa=0.7 (primary/diagnostic run):** 0
- **Survived at calibrated kappa=0.4 (status=in_band, the pool Phase 6/7/8 actually rank/simulate/report):** 13  (candidate_pool_status: **healthy**)
- **Melting-window relaxation:** widened +/-8K (4 relaxation round(s))
- **Exclusion breakdown (fixed kappa=0.7 run, 62 candidates evaluated):**
    - c1 melting window: 8 excluded
    - c2 absolute band [42,70C]: 1 excluded
    - c3 latent heat floor (kappa=0.7): 62 excluded
    - c4 cycling (>=300): 0 excluded, 7 flagged unreported (not excluded)
    - c5 supercooling (<=8K): 0 excluded, 7 flagged unknown (not excluded)
    - c6 charging feasibility (Tm<=Tm_target_capped): 48 excluded
    - c7 corrosion veto: 0 excluded
    - c8 safety exclusion: 0 excluded

### 5-6. Rank 1 / 2 / 3, with per-candidate criterion contributions (item 6)

**[FLAG] Borda and Copeland DISAGREE on Top-3 membership for this cluster** — Borda Top-3: ['savE® OM46', 'savE® OM49', 'n-Tricosane (C23)']; Copeland Top-3: ['RT50', 'savE® OM46', 'savE® OM49']. Both reported below/in the summary rather than picking one silently.

**#1 — savE® OM46** (Pluss Advanced Technologies, Organic)
- Tm=47.0 C, L=177 kJ/kg, k=0.350 W/m.K
- Consensus Borda score: **35.00**  |  Copeland score: **9**  |  Per-method rank: TOPSIS=2, PROMETHEE-II=3, VIKOR=1, GRA=11
- Monte Carlo Top-3 inclusion probability: **62.7%** (Top-1 retention: 26.8%)
- **Criterion contributions:** savE® OM46 ranked #1 driven primarily by melting-point fitness (+0.02) and thermal conductivity (+0.01), partially offset by below-peer supercooling (inverse) (-0.02).
- **Simulated performance (Phase 7):** annual solar fraction 71.8%, 1376 hours/year meeting delivery temp

**#2 — savE® OM49** (Pluss Advanced Technologies, Organic)
- Tm=49.0 C, L=224 kJ/kg, k=0.208 W/m.K
- Consensus Borda score: **34.00**  |  Copeland score: **9**  |  Per-method rank: TOPSIS=5, PROMETHEE-II=2, VIKOR=2, GRA=9
- Monte Carlo Top-3 inclusion probability: **21.1%** (Top-1 retention: 4.1%)
- **Criterion contributions:** savE® OM49 ranked #2 driven primarily by melting-point fitness (+0.21) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.05).
- **Simulated performance (Phase 7):** annual solar fraction 71.9%, 1355 hours/year meeting delivery temp

**#3 — n-Tricosane (C23)** (Literature, Organic n-alkane)
- Tm=47.5 C, L=232 kJ/kg, k=0.209 W/m.K
- Consensus Borda score: **31.00**  |  Copeland score: **5**  |  Per-method rank: TOPSIS=4, PROMETHEE-II=7, VIKOR=4, GRA=6
- Monte Carlo Top-3 inclusion probability: **17.0%** (Top-1 retention: 3.9%)
- **Criterion contributions:** n-Tricosane (C23) ranked #3 driven primarily by melting-point fitness (+0.06) and latent heat (+0.00), partially offset by below-peer supercooling (inverse) (-0.04).
- **Simulated performance (Phase 7):** annual solar fraction 72.9%, 1277 hours/year meeting delivery temp

### 7. Physics validation context

- **Spearman rho (MCDM Borda rank vs. simulated solar-fraction rank):** 0.885 (Copeland-vs-simulation rho=0.892, reported alongside Borda since they disagreed on Top-3)
- **Context for this rho — read together, not the bare number alone:** n=13 candidates, Kendall's W=0.2995 (ambiguous, BELOW the 0.6 ambiguous threshold), candidate_pool_status=healthy.
- **This cluster's rho is PROVISIONAL pending the Phase 5/6 candidate-pool expansion** — with W<0.6 and/or an undersized pool, a low rho here may reflect the MCDM ranking's own pre-existing instability rather than a genuine physics/MCDM disagreement; see physics_validation_summary_assam.txt for the full caveat-aware interpretation.
- **Physics-validation band: STRONG** (rho>0.8, strong validation).

### 8. Caveats

- **Imputed/unmeasured property in Top-3 candidate savE® OM46:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate savE® OM49:** thermal conductivity.
- **Imputed/unmeasured property in Top-3 candidate n-Tricosane (C23):** solid density, liquid density, solid specific heat, liquid specific heat, solid thermal conductivity, liquid thermal conductivity, thermal conductivity, cycling-stability count, flammability rating.
- **Feasibility window was relaxed** by +/-8K (4 round(s)) for this cluster, AND the latent-heat floor was calibrated down from kappa=0.7 to kappa=0.4 (status=in_band) — this Top-3 would not exist under the fixed-kappa=0.7 diagnostic run (0 survivors there).
- **Kendall's W = 0.2995, BELOW the 0.6 ambiguous-agreement threshold** (plan doc Section 9.5) — the four MCDM methods did not strongly agree with each other for this cluster's candidate pool.