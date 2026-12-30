# Pre-registration: Objective 1 PCM-ranking check, v2

**Status: FROZEN 2026-12-23 (approved: "Freeze as recommended"). No v2 experiment had been run.**
Do not edit sections 1 to 8. Deviations go in section 9.

## Decisions taken at freezing

- D1 headline design: (a), each state's own design. (b) is the cross-state comparison.
- D2 delivery basis: each state keeps its O1 basis. 45, 50, 60 C are sensitivities.
- D3 thermal margin: the canonical with-margin ranking is primary for all four states. The Tamil Nadu
  no-margin variant is reported as post hoc.
- D4 common plant (b): 100 L, 2.0 m2, 175 L/day, 45 C.
- D5 judgment values: h_w = 200 W/m2K, tie floor 5 kWh/yr, validation pass at 3 K and 10 %.
- D6 validation source: Nallusamy & Velraj 2009 (doi 10.1115/1.3197600) or Nallusamy et al. 2007
  (doi 10.1016/j.renene.2006.04.015), if the user supplies the PDF; else Reddy et al. 2014
  (doi 10.1155/2014/529280).

## 0. What was already seen (this check is not blind)

The v1 results (`outputs/common_physics_*.csv`, `outputs/tn_no_thermal_margin_*.csv`) and the
legacy per-state physics scripts were seen before this document was written. In particular the
Tamil Nadu thermal-margin variant was chosen after seeing simulation results. v2 predictions are
therefore not independent of v1.

## 1. Questions

- Q1. At a given design, does the choice of PCM change annual auxiliary energy by more than model uncertainty?
- Q2. Does the PCM tank beat a water tank of equal total volume?
- Q3. How much energy is lost by taking the MCDM Top-1 instead of the simulated best (regret)?
- Q4. Does the MCDM order agree with the simulated order, and does it do better than simple baselines?

## 2. Frozen inputs

Ranking files (read-only). Primary = the canonical file on disk.

| State | File (under `era5-<state>/data/processed/`) | SHA-256 (first 16) |
|---|---|---|
| Rajasthan | `mcdm_full_rankings.csv` | c76486f9bd511143 |
| Tamil Nadu (primary) | `pcm/mcdm_full_rankings.csv` | 8373108b41ab5fae |
| Tamil Nadu (secondary) | `pcm/no_thermal_margin/mcdm_full_rankings.csv` | da9c791e3db447e8 |
| Uttarakhand | `pcm/mcdm_full_scores_by_cluster.csv` | 3ff7b22de7c9bf14 |
| Assam | `mcdm_full_rankings.csv` | 0e3c73e56da4b899 |

- Candidate set: every row passing each ranking file (23, 26, 117, 49 regime-PCM rows).
- PCM properties: datasheet table `PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv`
  (SHA-256 5d3cd0dedb613d91),
  as `run_common_validation.py` reads it. Missing values use v1 defaults and are flagged per row.
- Weather: NASA POWER hourly, 2016 to 2025, all complete years (under 1 % fill, gaps interpolated).
  Per regime: the medoid plus 4 other points drawn without replacement (seed 20261223); all points if fewer than 5.

## 3. Model (`sim_v2.py`; v1 stays runnable)

- Same collector as v1: eta0 0.70, UL 5 W/m2K, 90 C cut-off. Tank UA 2 W/K. 60 s step. 1 water node.
- **Equal total volume (main):** tank volume V = the design's water volume. PCM volume displaces water
  one for one. Baseline = water tank of volume V. The v1 "added volume" case is also reported.
- **Heat transfer:** spherical capsules, inner radius 25 mm, aluminium wall 0.8 mm
  (Objective 2 `capsule_wall_*`). Per unit area: water film 1/h_w, wall conduction, and PCM
  conduction r/(5k) in series, on the capsule outer area.
  h_w = 200 W/m2K is an **assumption** (sweep 50 to 500). The v1 rule 800*(k/0.2) is run as a sensitivity.
- PCM: lumped enthalpy node, isothermal plateau (main case), latent heat returned on freezing.

### Required tests (each must be able to fail)

| Test | Pass |
|---|---|
| Energy balance with draws, losses, cooling | residual < 1e-6 of collector energy |
| Isothermal plateau, melting and freezing | PCM temperature within 0.01 K of Tm while 0 < melt fraction < 1 |
| Latent heat returned on full freeze | within 0.1 % of M*L |
| Time step 60 / 30 / 15 s | annual E_aux changes < 0.5 % |
| PCM mass to 0 | equals the water tank within 0.1 kWh/yr |
| Conductivity to infinity | h*A stays bounded by the film and wall terms |

### Sensitivities (one at a time, all PCMs)

Supercooling/hysteresis (datasheet value where present, missing ones flagged and run at 0 and 3 K);
mushy range 2 and 4 K; UA 1 and 4 W/K; 3 and 10 water nodes; h_w 50 and 500; capsule radius 10 and 40 mm;
v1 heat-transfer rule.

### Experimental comparison

Predict a published charging test with no fitted parameter. **Pass:** RMSE of water and PCM
temperature <= 3 K and stored-energy error <= 10 % (thresholds are our judgment).
Source not yet fixed, see D6. If it fails or cannot be done, the model is reported as unvalidated.

## 4. Designs

| Id | Tank V | Collector | Draw | Delivery | PCM amount |
|---|---|---|---|---|---|
| (a) state design | RJ 200, TN 150, UK 300, AS 200 L | 4, 2.5, 5, 4 m2 | 300, 150, 300, 300 L/day | 60, 60, 50, 50 C | v1 mass or volume |
| (b) common plant | 100 L | 2.0 m2 | 175 L/day | 45 C | volume fraction 10 % |
| (c1) undersized | 75 L | 1.5 m2 | 175 L/day | 45 C | 10 % |
| (c2) IS 12976 compliant | 300 L | 4.0 m2 | 175 L/day | 45 C | 10 % |

- (b) is read from the Objective 2 Rajasthan and Tamil Nadu configs (2026-12-23). The Uttarakhand and
  Assam configs still say 50 L and 1.5 m2, so there is no single four-state O2 plant.
- Draw shape and mains-temperature rule stay as in (a) for each state.
- IS 12976:2023 cl. 4.2: tank 1.5 to 2 times daily use and 40 to 100 L/m2. Tank/daily-use ratios are
  (a) 0.67, 1.0, 1.0, 0.67; (b) 0.57; (c1) 0.43; (c2) 1.71. Only (c2) meets both.
- Delivery temperature 45, 50, 60 C is run for design (a) in every state.
- PCM volume fraction 0, 5, 10, 20, 30, 50 % at equal total volume, all designs.
  (The v1 Uttarakhand bed is 57 % of 300 L, above the 40 % ceiling in the Objective 2 design space.)
- Melting-point sweep: Tm 35 to 70 C, 1 K steps, synthetic PCM (L 200 kJ/kg, density 850,
  cp 2.1/2.3 kJ/kgK, k 0.2 W/mK), per regime and design.

## 5. Metrics

- **Primary:** E_aux = sum over draws of m*c*max(0, T_delivery - T_water), kWh/yr.
- Secondary: solar fraction (equal to 1 - E_aux/demand, so it is not independent evidence),
  delivery hours after sunset, mean evening-draw temperature, latent energy cycled per year.
- Value per PCM and regime = mean over points and years. All metrics, all regimes, are reported.

## 6. Tie threshold

For two PCMs A and B in a regime, D = E_aux(A) - E_aux(B). Let u = the 95th percentile, over all
pairs, of |D_variant - D_main| across the section 3 sensitivities (time step included).
delta = max(u, 5 kWh/yr). If |D| <= delta the two are **tied**. The 5 kWh/yr floor is a judgment
(about 0.3 % of the (b) demand). u is computed per regime and design and reported.

## 7. Statistics (per regime and design)

- Spearman rho and Kendall tau-b, consensus rank against E_aux (sign chosen so + means agreement).
- p-values: exact permutation for n <= 9, else 100,000 permutations (seed 20261223), two-sided.
  For n = 4 the p-value is printed as "not meaningful". Rajasthan regime 0 is reported as too small.
- 95 % bootstrap intervals, 10,000 resamples of years and points (seed 20261223).
- Top-3 overlap with the simulated Top-3, counting tied PCMs as interchangeable.
- **Headline: regret** = E_aux(MCDM Top-1) - min E_aux, in kWh/yr, next to delta and to the expected
  regret of a random pick.
- Same numbers for TOPSIS, GRA, PROMETHEE II, VIKOR and the baselines: Tm only
  (|Tm - Tm_target|), latent heat only, random order (10,000 draws).

## 8. What each outcome will be taken to mean

| Outcome at a design | Statement |
|---|---|
| best-to-worst E_aux <= delta | "PCM choice does not matter at this design." Rank correlations are printed but not interpreted. |
| spread > delta, regret <= delta | "Choice matters; the MCDM Top-1 is as good as the best within model uncertainty." |
| spread > delta, regret > delta | "Choice matters; the MCDM Top-1 loses X kWh/yr." |
| regret <= Tm-only regret - delta | "MCDM adds value over Tm only." Otherwise "no added value shown over Tm only." |
| best PCM does not beat equal-volume water by > delta | "No demonstrated PCM benefit at this design." |
| Tm_target outside the near-best sweep range (within delta of the sweep best) | Reported as a disagreement. The target is not edited. |

A state statement needs the same outcome in more than half of its regimes; otherwise "mixed".
No parameter, criterion, weight or metric will be changed to move any of these.
"Validated" is used only for the simulator, only if the section 3 comparison passes.

## 8a. MCDM audit (listed in the task brief; written out here at freezing, before any v2 run)

- GRA: check normalisation, benefit/cost direction, reference series and rank order against a hand
  calculation. A real error is fixed only in a v2 copy; canonical files are not touched.
- Thermal margin: explain physically why it changes the Tamil Nadu result.
- Tm circularity: rank with Tm_fitness removed and with Tm_fitness alone; compare with section 7.
- Weights: entropy only, priors only, equal. Report Top-3 changes.
- Rajasthan regime 0 (4 candidates): filters are not relaxed.

## 9. Deviations log

Entries added 2026-12-23, after the v2 run. Sections 1 to 8 are unchanged.

1. **D3 rested on a wrong premise.** Only the canonical Tamil Nadu ranking uses the thermal-margin
   criterion. `USE_THERMAL_MARGIN` is False for Rajasthan and Assam, and Uttarakhand has no such
   criterion. So "with margin is primary for all four states" describes no single rule. The run kept the
   frozen rule "canonical file is primary"; the Tamil Nadu no-margin variant, which matches the other
   three states' rule, is still labelled post hoc. The choice goes back to the user.
   **Decided 2026-12-23, after seeing the v2 results ("Keep canonical"):** the canonical file stays primary.
2. **Draws are spread over the sub-steps of each hour.** v1 drew at the end of the hour. Needed because
   an hourly draw can exceed the water left in the tank at equal total volume.
3. **Implementation choices not fixed above:** capsule wall volume and heat capacity neglected; no
   tempering valve; hysteresis as separate heating and cooling curves; multi-node collector flow assumed
   to be 0.02 kg/s per m2.
4. **Experimental comparison not done.** No Nallusamy PDF was supplied and the Reddy 2014 fallback was
   not run. The simulator is unvalidated.
5. **h_w range.** The correlation quoted by Avargani et al. 2021 gives about 25 W/m2K at zero flow, below
   the 50 W/m2K lower end of the sweep. No extra run was made.
6. **Secondary metrics** are in `outputs_v2/summary.csv`, not tabulated in `RESULTS.md`.

## Sources used for this design

- Read (local PDF text): Abdelsalam 2020 (PCM helps below 150 L; about 40 % less volume); IS 12976:2023 cl. 4.2.
- Abstract or search excerpt only: Talmatsky & Kribus 2008 (no significant annual benefit; night reheating losses);
  Kousksou 2011 (excerpt: reproduces that; strong dependence on Tm, site-specific); Beltran & Martinez-Gomez 2019
  (MCDM and simulation disagreed); Rastogi 2014 (agreed); Mukhamet 2020 (MCDM + simulation + weight
  sensitivity); Zhilyaev 2025 (hysteresis model changes the best design); IEA SHC Task 32 C5/C7 excerpts
  (tank models validated; macro-encapsulated PCM showed little advantage in combistores).
