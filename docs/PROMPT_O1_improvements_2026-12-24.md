# Task: strengthen Objective 1 on six points and produce the per-regime results table

Work in `D:\Final Year Project\PCM-Selection-ML-model` with `D:\Final Year Project\.venv`.
Deliver both: answers written into the docs, and code where the answer needs new analysis.

## Rules
1. No `git commit`, `push`, `merge` or `rebase`.
2. Do not overwrite existing rankings, shortlists, recommendation cards or O2/O3/O4 inputs. New results go to `common_simulation/outputs_v3/`.
3. Before the first new run, write `common_simulation/PREREGISTRATION_v3.md`: what will be run, the metrics, and what each outcome will be taken to mean. Do not edit it after seeing results; log deviations.
4. Never tune a criterion, weight, K, feature set or parameter to get a nicer result. A null or negative result, properly shown, counts as success.
5. Every number in a doc or the paper must come from a file a script wrote. Every literature claim needs a source you opened yourself. Never invent cost, availability or cycle counts; write "not found".
6. Do not fill the results table with placeholders, guesses or example values.
7. Stop at each **[DECIDE]** and ask me, with a recommendation.

## Read first
- `docs/IMPROVEMENTS_2026-12-24.md`, `common_simulation/outputs_v2/RESULTS.md`, `common_simulation/DISAGREEMENTS_v2.md`.
- `D:\Final Year Project\.claude\Sources\`: start with `INDEX.md`; read the PCM-selection, solar water heater and PCM review papers relevant to each point (Gadhave 2023, Awan 2023, Singh 2025, Avargani 2021, IS 12976:2023, Bansal 1988, Cabeza 2011, Rathore 2024). Several `*_summary.md` files contain claims their papers do not support, so check the paper.

## Already in place (verify, then reuse; do not rebuild)
- Regimes are GMM clusters inside each state (14 in all: Rajasthan 3, Tamil Nadu 3, Uttarakhand 4, Assam 4), not whole states.
- BIC, AIC, silhouette, Davies-Bouldin, Calinski-Harabasz and bootstrap ARI exist for Rajasthan, Tamil Nadu and Assam. Uttarakhand's table has no AIC or bootstrap column and K=4 was set by hand.
- Tm-only, latent-only and random baselines, and weighting variants, exist in `outputs_v2`. The consensus ranking does not generally beat Tm-only selection.
- `cost` is a named ranking criterion but has no data for any material. Availability is not a criterion.

## Known problems that affect these points
- The 60 °C delivery basis cites a simulated daytime flow result (Avargani 2021) as if it were a tested overnight discharge.
- The GRA step lacks normalisation (Rajasthan, Tamil Nadu, Assam).
- The O2 collector model uses horizontal irradiance.
- Assam regimes C1 and C2 use identical NASA POWER data.

## 1. Regimes must describe places and seasons
- Map every grid point to its district. For each regime report districts covered, share of population, elevation range and a map.
- Show seasonal profiles per regime (monthly irradiance, air temperature, humidity, cloudiness), with spread and not only means.
- State for each regime what stays stable across seasons and what does not. Name a regime from its data, not from its state.
- **[DECIDE]** keep per-state clustering, or also run one pooled clustering of all four states as a comparison.

## 2. Justify the number of clusters
- One common protocol for all four states: K=2..12; BIC, AIC, ICL, silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI, and a spatial-block resampling ARI (neighbouring grid points are not independent).
- State the selection rule before running it. Where BIC keeps falling with K, say so and say which measure decided.
- Feature ablation: drop each feature and each feature group, refit, report ARI against the full model. Also vary covariance type and random seed.
- Report membership probabilities and flag regimes that are small or unstable.
- **[DECIDE]** if the rule gives a different K from the current one for any state, before changing anything downstream.

## 3. Justify the ranking criteria
- A table: criterion, why it matters for a water heater, direction, unit, data coverage (% real, % imputed, % missing), and the link to operating temperature or required storage.
- Cover melting temperature, latent heat, conductivity, density (and volumetric latent heat without double counting), supercooling, cycling, corrosion/compatibility, cost and availability.
- A criterion with no data must be removed or reported as a separate screening note, never silently kept.
- Derive the required heat storage and melting window from the demand and tank temperature, showing the arithmetic.

## 4. Use real commercial specifications
- For every material that reaches a Top-3 in any regime: manufacturer datasheet URL and access date, melting and freezing range, latent heat (and the temperature window it was measured over), conductivity, cycles tested, compatible container materials, and supplier in India.
- Candidate makers: Rubitherm RT, PLUSS savE OM/HS, PureTemp, PlusICE, CrodaTherm. A literature-only material must be labelled as not commercially available.
- Where a datasheet differs from the project database, list both and rerun with the datasheet value.
- Operating-temperature check: from the hourly tank simulation per regime, report the share of days each shortlisted PCM fully melts and refreezes. A material that rarely melts fails, whatever its score.
- **[DECIDE]** the delivery temperature basis (45, 50 or 60 °C) before final ranking. Show all three.

## 5. Weights must not be arbitrary
- Describe the current entropy + prior blend and where each prior comes from. Do not call it AHP unless a pairwise matrix is elicited and its consistency ratio reported.
- Compare: entropy only, CRITIC, equal, prior only, the current blend, and random weights (Dirichlet, 5,000 draws).
- Report per regime: Top-1 and Top-3 changes, rank acceptability, and rank reversal when a candidate is added or removed.
- **[DECIDE]** whether to collect a real pairwise comparison from me or the guide.

## 6. Conventional baselines
- Baselines: melting point closest to target; highest latent heat inside the feasible window; highest volumetric latent heat; random feasible choice; one single PCM for all regimes (tests whether climate awareness matters at all).
- Judge each against the thermal simulation using auxiliary energy regret, with intervals.
- State plainly, per state and plant design, whether the framework adds information. If it does not, say so and explain why (for example, few feasible candidates or differences smaller than model uncertainty).
- The simulator is not validated. Try the comparison with the Nallusamy data reprinted in Fetsov 2023 section 4.3; report the error whatever it is.

## Results table (generated by one script, CSV and LaTeX)
| Climate regime | Districts / area | Dominant conditions | Top PCM | Melting range (datasheet) | Suitability score | Ranking stability |
|---|---|---|---|---|---|---|

- Suitability score: define it once (recommended: TOPSIS closeness, 0-1, under the nominal weights) and say it is relative within a regime, not comparable across regimes.
- Ranking stability: Monte Carlo Top-3 inclusion and Top-1 retention with the number of draws.
- Flag rows where the Top-1 is fragile, rarely melts, or has no confirmed supplier.

## Web research
Search for sources to support or challenge each choice, and open each one before citing it. Leads from a first pass (not yet opened or verified):
- Cluster number and stability: doi 10.1007/s11222-015-9566-5; doi 10.1080/03610918.2017.1303726.
- Indian climate zoning: doi 10.1007/s40009-022-01109-7; doi 10.1002/joc.4335; doi 10.1016/j.buildenv.2025.113633.
- MCDM weights and rank reversal: doi 10.5545/sv-jme.2021.7356; doi 10.3390/app10062116; doi 10.1590/0101-7438.2018.038.02.0331.
- Rankings checked by simulation: doi 10.1016/j.jobe.2019.02.018; doi 10.1016/j.energy.2020.119102.
- Melting temperature for domestic hot water: doi 10.1016/j.ijft.2021.100075; doi 10.1016/j.solener.2011.05.012; doi 10.1016/j.tsep.2020.100573.
- Datasheets: rubitherm.eu, pluss.co.in/knowledge-center/data-sheets, puretemp.com/home/data-sheets, pcmproducts.net, crodaindustrialspecialties.com. The first pass found no numeric cycle counts and confirmed an Indian supplier only for PLUSS.

## Deliverables
1. `docs/OBJECTIVE1_REVIEW_RESPONSES.md`: one section per point with the answer, evidence files, sources and what is still unresolved.
2. New scripts plus `common_simulation/outputs_v3/`, rebuilt by one command.
3. `docs/pcm_datasheet_register.csv`.
4. The results table.
5. Proposed paper changes in a new file; do not edit `main.tex` until I say so.
6. A final list: done, not done, and why.

Start by checking "Already in place", then show me the draft preregistration before running anything.
