# Objective 1 review responses

Analysis date 2026-12-24. Plan frozen beforehand in `common_simulation/PREREGISTRATION_v3.md`; deviations are logged in its section 11. All new outputs are in `common_simulation/outputs_v3/`. No existing ranking, shortlist, card or O2/O3/O4 input was changed. Rebuild: `python common_simulation/run_v3.py` (run end to end on 2026-12-24; it reproduced every output).

Regime ids: RJ, TN, UK, AS plus the saved cluster number.

## 1. Regimes as places and seasons

**Answer.** The 14 regimes can be described by district, population, elevation and monthly climate, but most differences between regimes of one state change with the season.

| Regime | Name from data | Grid points | Share of state's covered population | Districts (largest) | Elevation m |
|---|---|---|---|---|---|
| RJ2 | warm, dry, clear-sky, upland (lower irradiance) | 128 | 49% | Jaipur, Alwar, Bharatpur, Ajmer (20) | 158 to 491 |
| RJ0 | mild, dry, clear-sky, upland | 109 | 31% | Udaipur, Bhilwara, Banswara, Kota (20) | 101 to 756 |
| RJ1 | warm, dry, clear-sky, upland (higher irradiance) | 83 | 20% | Jodhpur, Nagaur, Barmer, Jalor (12) | 43 to 388 |
| TN2 | warm, humid, moderately clear, low-lying | 46 | 43% | Thiruvallur, Kancheepuram, Thiruvarur, Chennai (17) | 0 to 385 |
| TN0 | warm, moderate humidity, moderately clear, upland | 46 | 29% | Tiruchirappalli, Madurai, Namakkal, Tirunelveli (18) | 18 to 386 |
| TN1 | warm, moderate humidity, moderately clear, hill/foothill | 41 | 29% | Coimbatore, Salem, Erode, Tirupathur (17) | 285 to 1283 |
| UK0 | mild, dry, clear-sky, upland | 10 | 35% | Hardwar, Udham Singh Nagar, Bijnor, Rampur (7) | 196 to 636 |
| UK1 | cooler, dry, clear-sky, mountain | 23 | 38% | Nainital, Almora, Dehradun, Rampur (9) | 276 to 2369 |
| UK2 | cooler, moderate humidity, moderately clear, mountain | 9 | 23% | Dehradun, Tehri Garhwal, Garhwal, Uttarkashi (5) | 726 to 1979 |
| UK3 | cooler, moderate humidity, cloudier, mountain | 3 | 3% | Chamoli (1) | 1865 to 2510 |
| AS1 | mild, humid, cloudier, low-lying (higher irradiance) | 30 | 47% | Nagaon, Barpeta, Kamrup (15) | -12 to 179 |
| AS0 | cooler, humid, cloudier, low-lying | 21 | 25% | Cachar, Karimganj, Jorhat, Golaghat (10) | 7 to 433 |
| AS2 | cooler, humid, cloudier, upland | 16 | 15% | Baksa, Chirang, Udalguri, Darrang (8) | 240 to 993 |
| AS3 | mild, humid, cloudier, low-lying (lower irradiance) | 13 | 13% | Dibrugarh, Tinsukia, Charaideo, Lakhimpur (6) | 58 to 773 |

The district counts are in brackets.

**Stable and seasonal.** A contrast is "stable" when the regimes of a state keep the same order in at least 10 of 12 months. Only Uttarakhand's air temperature passes (12 of 12). Every other state and variable is seasonal (3 to 9 months).

**Finding to report.** 5 of the 45 Uttarakhand grid points lie outside Uttarakhand (in Uttar Pradesh: Rampur 2, Moradabad, Bijnor, Muzaffarnagar), 12.5% of the state's weight and about 25% of UK0's. Smaller cases: Rajasthan 9 points (2% of weight), Tamil Nadu 5 (5%), Assam 2 (2.8%). Nothing was changed.

**Pooled comparison (D1).** One clustering of all four states on their 13 common features recovers the four states exactly at K=4 (ARI 1.00). Its best agreement with the 14 regimes is 0.79 at K=8. Per-state clustering therefore adds within-state detail that pooling does not reproduce.

**Indian zoning literature.** Bansal and Minke (1988) delineate six climatic zones for India from climate parameters. Bharath et al. (2015, doi 10.1002/joc.4335) obtain 28 homogeneous temperature regions for India. Gupta et al. (2025, doi 10.1016/j.buildenv.2025.113633) propose a district-level zoning map (only title and metadata were readable). None of these is a solar water heating zoning, so none validates these regimes.

**Evidence.** `regime_table.csv`, `regime_districts.csv`, `point_districts.csv`, `regime_monthly_profiles.csv`, `regime_seasonal_profiles.csv`, `regime_contrast_stability.csv`, `regime_map.png`, `profile_{ghi,ta,rh,kt}.png`, `pooled_clustering.csv`. District boundaries: geoBoundaries IND ADM2 (ODbL).

**Unresolved.** The Uttarakhand points outside the state. Population share is the share of the clustered grid points, not of the census population of each district.

## 2. Number of clusters

**Rule (stated before running).** Highest spatial-block ARI among K=2..12 whose smallest cluster has at least 3 points; the smallest K within 0.05 of it.

**Answer.** The rule gives the current K in all four states (RJ 3, TN 3, UK 4, AS 4), so nothing downstream changed. BIC, AIC and ICL keep falling up to K=12 in every state, so they did not decide; spatial-block ARI did.

| State | K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Bootstrap ARI | Spatial-block ARI | Smallest cluster |
|---|---|---|---|---|---|---|---|
| Rajasthan | 3 | 0.29 | 1.26 | 156.6 | 0.83 | 0.62 | 83 |
| Tamil Nadu | 3 | 0.25 | 1.56 | 36.6 | 0.61 | 0.48 | 41 |
| Uttarakhand | 4 | 0.36 | 0.94 | 28.7 | 0.68 | 0.46 | 3 |
| Assam | 4 | 0.30 | 1.31 | 31.5 | 0.65 | 0.49 | 13 |

The stability is only moderate. These are not sharply separated climate types.

**Ablation (ARI against the full model, median and minimum).**

| State | Drop one feature | Drop a feature group | Covariance type | Seed |
|---|---|---|---|---|
| Rajasthan | 0.99 / 0.79 | 0.99 / 0.74 | 0.75 / 0.65 | 1.00 / 1.00 |
| Tamil Nadu | 0.98 / 0.94 | 0.97 / 0.35 | 0.65 / 0.45 | 1.00 / 0.68 |
| Uttarakhand | 1.00 / 0.55 | 1.00 / 0.65 | 0.77 / 0.65 | 1.00 / 0.73 |
| Assam | 1.00 / 0.64 | 1.00 / 0.79 | 0.87 / 0.69 | 1.00 / 0.57 |

`Tm_target_C` is constant in every state (and `n_days_used` in Uttarakhand), so it carries no information.

**Flags.** No point has membership probability below 0.8. UK3 is small (3 points). The refit Assam cluster matching saved cluster 0 is unstable (bootstrap Jaccard 0.60).

**Sources.** Hennig and Lin (2015, doi 10.1007/s11222-015-9566-5) note that choosing the number of clusters is hard and propose calibrating validity indexes against a null model that keeps features such as spatial autocorrelation. That calibration was not done here. Jaki et al. (2018, doi 10.1080/03610918.2017.1303726) advise against the non-parametric bootstrap for validating mixture models, because repeated points can create extra classes. This challenges the bootstrap ARI column, so the rule rests on the spatial-block figure.

**Evidence.** `cluster_number_metrics.csv`, `cluster_number_decision.csv`, `cluster_membership.csv`, `cluster_regime_flags.csv`, `cluster_ablation.csv`.

**Unresolved.** No null-model test that there is any cluster structure at all. The saved Uttarakhand script chose K by a rank vote of silhouette, Davies-Bouldin and Calinski-Harabasz, and its vote table is not on disk.

## 3. Ranking criteria

| Criterion | Why it matters for a water heater | Direction | Unit | Data: real / imputed / missing | Link to operating temperature or storage |
|---|---|---|---|---|---|
| Melting fit | Must melt on sunny days and freeze during the draw | closer to target | °C | 100 / 0 / 0 | sets the melting window |
| Latent heat | Heat stored per kg | higher | kJ/kg | 100 / 0 / 0 (UK 98 / 2 / 0) | required storage |
| Volumetric latent heat | Heat stored per litre of tank given up | higher | MJ/m³ | RJ 69/31/0, TN 97/3/0, UK 81/19/0, AS 61/22/17 | storage in a fixed tank |
| Conductivity | Charge and discharge rate | higher | W/mK | real 25 to 50%, rest imputed (AS 17% missing) | power, not capacity |
| Supercooling | Delays heat release | lower | K | imputed TN 82%, RJ 44%, AS 31% | lowers the usable freeze temperature |
| Cycling | Life of the material | higher | cycles | real 3 to 25% | none |
| Corrosion / compatibility | Container life | lower | score | 0 real, 100% proxy | none |
| Cost | Affordability | lower | per kg | 100% missing | none |
| Availability | Can it be bought | not a criterion | | not collected for ranking | none |

Density enters only through volumetric latent heat, so it is not counted twice.

**Cost.** It has no data for any material. It is an all-missing column and the methods do not change when its weight is rescaled, so removing it cannot change any rank. It should be removed from the criteria list and reported as a screening note. Availability is treated the same way (register in section 4).

**Storage and melting window (arithmetic).** Evening demand E = (share of draw from 17:00) × daily draw × 4.186 kJ/kgK × (T_delivery − T_mains). Required latent heat L = 0.5 × E / PCM mass, where 0.5 is the PCM's assumed share. At 45 °C:

| Design | PCM mass | Evening demand | Required latent heat |
|---|---|---|---|
| b (common plant, 100 L, 2 m², 175 L/day, 10% PCM) | 9 kg | RJ 8.3 to 8.8, TN 7.0 to 7.3, UK 8.7 to 14.6, AS 10.7 MJ/day | RJ 459 to 488, TN 389 to 403, UK 484 to 813, AS 593 to 596 kJ/kg |
| a (each state's larger plant) | 31.5 to 153 kg (50 kg RJ and AS) | 6.0 to 25.1 MJ/day | RJ 142 to 151, TN 95 to 99, UK 49 to 82, AS 183 to 184 kJ/kg |

The shortlisted materials offer about 180 to 250 kJ/kg. In the common plant, 10% PCM therefore cannot supply half of the evening demand with any of them. This is a sizing limit, not a ranking fault. The common-plant tank (100 L for 175 L/day) is also below the 1.5 to 2 days of use that IS 12976:2023 section 4.2 asks for.

**Melting window.** The lower bound is the delivery temperature. The upper bound is what the tank reaches. With no PCM, design b's daily maximum is at least 55 °C on 77 to 82% of days in Rajasthan, 91 to 92% in Tamil Nadu, 24 to 68% in Uttarakhand and 42 to 56% in Assam (`tank_temperature_reach.csv`).

**Literature.** Gadhave (2023) selects domestic water heating PCMs with melting points of 30 to 60 °C. Singh et al. (2025) report paraffins of 50 to 70 °C as effective buffers. Douvi et al. (2021, doi 10.1016/j.ijft.2021.100075) state the trade-off: high enough to give hot water, low enough for the collector to melt it fully. Cabeza et al. (2011) list large latent heat, high conductivity, a melting temperature in the operating range, little subcooling, stability and low cost.

**Evidence.** `criteria_coverage.csv`, `storage_requirement.csv`, `tank_temperature_reach.csv`.

**Unresolved.** Corrosion data are proxies for every material. Cost and availability data do not exist in the project.

## 4. Commercial specifications

**Answer.** `docs/pcm_datasheet_register.csv` lists every material that reaches a Top-3, plus three that enter only after the datasheet rerun.

- Maker data sheets opened: savE OM46, OM49, OM55 (PLUSS); RT45HC, RT50, RT57HC (Rubitherm).
- Partial: PureTemp 58 and 60 (maker library page only), PlusICE A58 (2021 range brochure), CrodaTherm 60 (maker poster; data sheet needs login).
- No commercial data sheet: PureTemp 53, and every literature material (alkanes, myristic acid and its composites, palmitic-stearic acid/expanded graphite). These are not commercially available as characterised in the database.
- Supplier in India: confirmed only for PLUSS.

**Differences from the database that matter.** OM55 conductivity: sheet 0.10 to 0.16 W/mK, database 0.43. OM49: 0.27 to 0.33, database 0.21. PureTemp 60: maker page 57 °C and 200 J/g, database 61 °C and 220 kJ/kg. PlusICE A58: 240 kJ/kg and density 820, database 215 and 910.

**Rerun with datasheet values.** The Top-3 changes in 16 of 17 rankings and the Top-1 in 13 (`datasheet_rerun_rankings.csv`). In Assam, RT45HC, RT50 and n-docosane enter. The rankings are therefore sensitive to the source of the property values. The frozen rankings were not overwritten.

**Operating-temperature check** (share of days a PCM melts fully and refreezes within 24 h; fails below 25%; regime medoid, ten years).

| State | Design a: mean share, fails | Design b: mean share, fails |
|---|---|---|
| Rajasthan | 53%, 0 of 23 | 64%, 0 of 23 |
| Tamil Nadu | 59%, 0 of 26 | 78%, 0 of 26 |
| Uttarakhand | 8%, 114 of 117 | 37%, 30 of 117 |
| Assam | 45%, 0 of 49 | 67%, 0 of 49 |

Uttarakhand's large plant (170 L of PCM) rarely melts almost anything. In the common plant, UK3's Top-3 all fail (11 to 18%), so UK3 is flagged "rarely melts". The share is the same at 45, 50 and 60 °C because the simulator has no tempering valve: delivery temperature changes auxiliary energy, not tank temperature. See `operating_check.csv`.

**Delivery temperature (D3).** 45 °C is the headline, with 50 and 60 °C shown. The 60 °C basis in the old work cites Avargani et al. (2021), a CFD study of about 7 h of daytime operation, not a tested overnight discharge.

**Unresolved.** Cycle counts for Rubitherm, PureTemp 58/60 and PlusICE A58; container compatibility for every product; Indian suppliers other than PLUSS; price.

## 5. Weights

**Current blend.** A mix of entropy weights (from the spread of the candidate data) and prior weights set by the project. It is not AHP: no pairwise matrix was elicited and no consistency ratio exists. The reproduction gate passed: all 17 regime rankings were reproduced with zero rank difference (`mcdm_reproduction.csv`).

**Top-1 / Top-3 changes against the current blend (out of 17 rankings).**

| Weights | GRA as in file | GRA normalised |
|---|---|---|
| current blend | 0 / 0 | 5 / 4 |
| CRITIC | 11 / 15 | 8 / 11 |
| entropy only | 11 / 10 | 7 / 6 |
| equal | 12 / 15 | 8 / 10 |
| prior only | 11 / 15 | 7 / 10 |

**Random weights (5,000 uniform Dirichlet draws), share of draws in which the current Top-1 stays first.** RJ0 0.64, RJ1 0.82, RJ2 0.18; TN canonical 0.22, 0.33, 0.46; Uttarakhand 0.02 to 0.05; Assam 0.05 to 0.07. Only RJ0 and RJ1 keep their Top-1 in more than half of the draws.

**Rank reversal.** Removing one candidate (241 cases) reversed at least one pair in 104 and changed the leader in 31. Adding a near-miss candidate (582 cases) reversed pairs in 346 and changed the leader in 104. Aires and Ferreira (2018, doi 10.1590/0101-7438.2018.038.02.0331) review this as a known weakness of TOPSIS, PROMETHEE and related methods.

**Pairwise comparison (D4).** Not collected.

**Evidence.** `weights_schemes.csv`, `weights_rank_acceptability.csv`, `rank_reversal.csv`.

**Unresolved.** No expert or user preference supports any weight set. The GRA step lacks normalisation in the Rajasthan, Tamil Nadu and Assam files; the effect is shown above and the files were not changed.

## 6. Conventional baselines

**Measure.** Regret is the extra auxiliary energy (kWh/yr) of the chosen PCM over the best feasible PCM in the same regime. A state "adds information" when the baseline's regret exceeds the framework's by more than the model uncertainty delta in more than half of its regimes. Assam C1 and C2 share weather and count once.

**Statement per state and design.**

| State | a (large plant) | b (common plant, 45 °C) | c1 (75 L) | c2 (300 L) |
|---|---|---|---|---|
| Rajasthan | no added value shown | no added value shown | no added value shown | no added value shown |
| Tamil Nadu | only over the cross-state single PCM | adds over melting-point-only and random | adds over melting-point-only and random | no added value shown |
| Uttarakhand | adds over volumetric-latent-heat only | no added value shown | no added value shown | no added value shown |
| Assam | no added value shown | no added value shown | no added value shown | no added value shown |

At other delivery temperatures the pattern changes a little (for example Tamil Nadu's large plant at 45 °C adds over melting-point-only); all variants are in `baselines_state.csv`.

No state and design shows the framework adding information over all baselines. The framework does not, in general, add information.

**Mean regret per state (kWh/yr).**

| Method | a: RJ / TN / UK / AS | b: RJ / TN / UK / AS |
|---|---|---|
| Framework Top-1 | 13.9 / 14.6 / 37.0 / 21.7 | 4.9 / 0.0 / 4.4 / 7.2 |
| Melting point closest to target | 1.0 / 0.0 / 30.4 / 0.0 | 9.7 / 8.7 / 4.8 / 5.3 |
| Highest latent heat | 7.3 / 16.8 / 39.9 / 35.2 | 4.3 / 4.9 / 6.5 / 4.2 |
| Highest volumetric latent heat | 7.9 / 7.5 / 124.3 / 13.1 | 2.4 / 2.6 / 9.9 / 0.0 |
| Random feasible | 19.8 / 13.5 / 73.4 / 30.3 | 6.4 / 6.6 / 9.4 / 7.1 |
| One PCM per state | none / 14.6 / 47.8 / 29.3 | none / 0.0 / 5.2 / 7.9 |

- At the large plants, picking the melting point closest to the target is within delta of the best PCM in all 14 regimes; the framework is in 8.
- In the common plant the framework is within delta in 13 of 14 regimes, melting-point-only in 9. Candidates differ by little there (spread about 13 to 19 kWh/yr against delta 5 to 10).
- **One PCM for all regimes:** no material is feasible in all 14, so this test of climate awareness cannot be run within the feasible sets. A single simulated-best material (not restricted to feasible ones) does better than any Rajasthan feasible material in design b (regret -12.5 kWh/yr), so the feasibility screen excludes better materials there.
- UK3 (and at 60 °C also UK1 and UK2) does better with water than with its best PCM.

**Why.** Differences between candidates are often no larger than the model uncertainty, pools are small in Rajasthan (4 to 11), and the melting-point target already carries most of the useful signal.

**Intervals.** 95% bootstrap intervals over years and grid points are in `baselines_regime.csv`. Tilted-collector sensitivity (design a) gives the same pattern (`design = a_tilted`). The rerun reproduced the v2 auxiliary energies (916 rows, maximum difference below 1e-11 kWh).

### Experiment comparison (Nallusamy data, reprinted in Fetsov 2023 section 4.3, Fig. 7)

The simulator **fails** this test. Points were digitised by eye (about ±1 K, ±1 min). No parameter was fitted.

| Case | Water RMSE K | PCM RMSE K | Stored energy error at 30 / 60 / 90 min | Verdict (limit 3 K and 10%) |
|---|---|---|---|---|
| Melting at 60 °C | 2.13 | 5.13 | +54% / +3% / -18% | fail |
| Melting over 315 to 334 K | 2.98 | 3.25 | -19% / -7% / +2% | fail |

The measured data show melting starting near 315 K, so a single melting point is the weaker assumption. The baseline differences above are therefore model results only. Evidence: `nallusamy_errors.csv`, `nallusamy_digitised.csv`, `nallusamy_simulated.csv`.

**Literature on checking rankings by simulation.** Beltrán and Martínez-Gómez (2019, doi 10.1016/j.jobe.2019.02.018) found that MCDM rankings of wallboard PCMs disagree with building energy simulation. Kousksou et al. (2011, doi 10.1016/j.solener.2011.05.012) examine, numerically, cases where PCM in solar hot water gives no benefit because of night losses.

## Results table

Generated by `common_simulation/v3_results_table.py` as `outputs_v3/results_table.csv` and `.tex`. The suitability score is TOPSIS closeness (0 to 1) under the current weights; it is relative within a regime and not comparable between regimes. Stability is over 5,000 uniform Dirichlet weight draws.

| Climate regime | Districts / area | Dominant conditions | Top PCM (consensus Top-1) | Melting range (datasheet) | Suitability score | Ranking stability | Flags |
|---|---|---|---|---|---|---|---|
| RJ2 warm, dry, clear-sky, upland (lower irradiance) | Jaipur; Alwar; Bharatpur; Ajmer (20 districts, 49% of state population covered) | GHI 5.1 kWh/m2/d; Ta 14 to 35 C; RH 46 %; kt 0.71 to 0.96 | Palmitic-stearic acid/Expanded graphite | no commercial datasheet (database 55.2 C) | 0.599 | Top-3 33%, Top-1 18% (5000 draws) | fragile; no confirmed supplier in India |
| RJ0 mild, dry, clear-sky, upland | Udaipur; Bhilwara; Banswara; Kota (20 districts, 31% of state population covered) | GHI 5.2 kWh/m2/d; Ta 17 to 35 C; RH 51 %; kt 0.62 to 0.98 | savE® OM55 | 55 C | 0.895 | Top-3 100%, Top-1 64% (5000 draws) | none |
| RJ1 warm, dry, clear-sky, upland (higher irradiance) | Jodhpur; Nagaur; Barmer; Jalor (12 districts, 20% of state population covered) | GHI 5.4 kWh/m2/d; Ta 16 to 35 C; RH 42 %; kt 0.79 to 0.98 | PureTemp 60 | 57 C | 0.861 (not the highest) | Top-3 98%, Top-1 82% (5000 draws) | no confirmed supplier in India |
| TN2 warm, humid, moderately clear, low-lying | Thiruvallur; Kancheepuram; Thiruvarur; Chennai (17 districts, 43% of state population covered) | GHI 5.3 kWh/m2/d; Ta 24 to 31 C; RH 74 %; kt 0.69 to 0.94 | RT57HC | 55 to 58 (peak 57) C | 0.623 | Top-3 81%, Top-1 46% (5000 draws) | fragile; no confirmed supplier in India |
| TN0 warm, moderate humidity, moderately clear, upland | Tiruchirappalli; Madurai; Namakkal; Tirunelveli (18 districts, 29% of state population covered) | GHI 5.3 kWh/m2/d; Ta 24 to 31 C; RH 72 %; kt 0.71 to 0.92 | RT57HC | 55 to 58 (peak 57) C | 0.633 | Top-3 58%, Top-1 22% (5000 draws) | fragile; no confirmed supplier in India |
| TN1 warm, moderate humidity, moderately clear, hill/foothill | Coimbatore; Salem; Erode; Tirupathur (17 districts, 29% of state population covered) | GHI 5.3 kWh/m2/d; Ta 23 to 30 C; RH 72 %; kt 0.70 to 0.94 | RT57HC | 55 to 58 (peak 57) C | 0.626 (not the highest) | Top-3 71%, Top-1 33% (5000 draws) | fragile; no confirmed supplier in India |
| UK0 mild, dry, clear-sky, upland | Hardwar; Udham Singh Nagar; Bijnor; Rampur (7 districts, 35% of state population covered) | GHI 4.8 kWh/m2/d; Ta 14 to 33 C; RH 55 %; kt 0.66 to 0.96 | PureTemp 58 | 58 C | 0.653 | Top-3 24%, Top-1 4% (5000 draws) | fragile; no confirmed supplier in India |
| UK2 cooler, moderate humidity, moderately clear, mountain | Dehradun; Tehri Garhwal; Garhwal; Uttarkashi (5 districts, 23% of state population covered) | GHI 4.9 kWh/m2/d; Ta 9 to 26 C; RH 59 %; kt 0.57 to 0.91 | PureTemp 58 | 58 C | 0.646 | Top-3 20%, Top-1 2% (5000 draws) | fragile; no confirmed supplier in India |
| UK1 cooler, dry, clear-sky, mountain | Nainital; Almora; Dehradun; Rampur (9 districts, 38% of state population covered) | GHI 4.9 kWh/m2/d; Ta 10 to 26 C; RH 59 %; kt 0.59 to 0.96 | PureTemp 58 | 58 C | 0.653 | Top-3 24%, Top-1 5% (5000 draws) | fragile; no confirmed supplier in India |
| UK3 cooler, moderate humidity, cloudier, mountain | Chamoli (1 districts, 3% of state population covered) | GHI 4.6 kWh/m2/d; Ta -1 to 14 C; RH 62 %; kt 0.58 to 0.80 | PureTemp 53 | no commercial datasheet (database 53 C) | 0.692 | Top-3 25%, Top-1 2% (5000 draws) | fragile; rarely melts; no confirmed supplier in India |
| AS1 mild, humid, cloudier, low-lying (higher irradiance) | Nagaon; Barpeta; Kamrup Metropolitan; Kamrup (15 districts, 47% of state population covered) | GHI 4.2 kWh/m2/d; Ta 16 to 29 C; RH 77 %; kt 0.62 to 0.93 | savE® OM49 | 49 C | 0.580 (not the highest) | Top-3 14%, Top-1 7% (5000 draws) | fragile |
| AS0 cooler, humid, cloudier, low-lying | Cachar; Karimganj; Jorhat; Golaghat (10 districts, 25% of state population covered) | GHI 4.4 kWh/m2/d; Ta 16 to 28 C; RH 77 %; kt 0.61 to 0.91 | savE® OM46 | 47 C | 0.619 (not the highest) | Top-3 25%, Top-1 5% (5000 draws) | fragile |
| AS2 cooler, humid, cloudier, upland | Baksa; Chirang; Udalguri; Darrang (8 districts, 15% of state population covered) | GHI 4.3 kWh/m2/d; Ta 16 to 29 C; RH 78 %; kt 0.62 to 0.93 | savE® OM46 | 47 C | 0.676 | Top-3 25%, Top-1 7% (5000 draws) | fragile |
| AS3 mild, humid, cloudier, low-lying (lower irradiance) | Dibrugarh; Tinsukia; Charaideo; Lakhimpur (6 districts, 13% of state population covered) | GHI 3.9 kWh/m2/d; Ta 16 to 29 C; RH 76 %; kt 0.55 to 0.89 | savE® OM46 | 47 C | 0.618 (not the highest) | Top-3 25%, Top-1 5% (5000 draws) | fragile |

The CSV also gives the Top PCM under datasheet values, the melt-and-refreeze share and the regret. Rows with Top-1 retention below 50% are flagged "fragile".

## Done and not done

**Done:** regimes by district, season and map; one cluster-number protocol with ablations; criteria coverage, storage arithmetic and weight tests; datasheet register and rerun; hourly simulation with melt check and baselines; experiment comparison; results table; proposed paper changes (`docs/PAPER_CHANGES_OBJECTIVE1.md`).

**Not done, and why:**
- Cycle counts, compatible containers and Indian suppliers for most products: not found on any page opened.
- PureTemp data-sheet PDFs: not retrieved; maker web page values used.
- Price and availability: no data.
- Pairwise (AHP) weights: not collected (decision D4).
- Null-model test for cluster structure: not run.
- Validation of the simulator: the one experiment comparison fails. No field or bench data.
- The GRA normalisation, collector tilt and delivery-basis problems are measured here but existing outputs were not changed.
- Some listed leads were opened only as title or abstract, and doi 10.1016/j.tsep.2020.100573 and 10.1016/j.energy.2020.119102 gave too little text to cite; the Indian zoning papers were not read in full.

## How to present these results

Present this as an honest evaluation: the framework produces shortlists, but mostly does not beat simple rules such as picking by melting point. Do not claim it selects the best material.

## Left for after submission

- Fixing the simulator (it fails the Nallusamy comparison).
- Asking suppliers for cycle counts and prices.
- Re-running the older rankings with the missing GRA normalisation step.

If the deadline is further off than expected, do the simulator first, since the comparison with simple rules depends on it.
