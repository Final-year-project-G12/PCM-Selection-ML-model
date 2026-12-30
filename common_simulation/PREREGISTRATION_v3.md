# Pre-registration v3: Objective 1 on six points

**Status: FROZEN 2026-12-24 (user: "Freeze and run"). No v3 run had been made.**
Sections 1 to 10 and the decisions are not edited. Deviations go in section 11.

## 0. What has already been seen (v3 is not blind)

All v1 and v2 results (`outputs/`, `outputs_v2/`), the legacy per-state scripts, and every existing
BIC/silhouette table were seen before this was written. Questions repeated from v2 are re-analyses,
not independent tests. Rules that pick something (K, delivery basis) are chosen with that knowledge.

## 1. Check of "already in place" (2026-12-24)

| Claim | Result |
|---|---|
| 14 regimes: RJ 3, TN 3, UK 4, AS 4 | Confirmed |
| Cluster metrics for RJ, TN, AS; UK lacks AIC and bootstrap | Confirmed |
| UK K=4 set by hand | **Partly.** `05_cluster_uttarakhand.py` now picks K by a rank-sum vote (silhouette, DB, CH) with no override; its comment says this gives 4. The `k_vote` file it writes is not on disk, so the outputs predate that code or the file was removed. `main.tex` still says K=4 was fixed after inspection |
| (found) `main.tex`: UK BIC is lowest at k=5 | **Disagrees** with `bic_selection_uttarakhand.csv`, where K=10 (the largest tried) is lowest |
| Tm-only, latent-only, random baselines and weighting variants exist | Confirmed (variants for designs a and b only) |
| Consensus does not generally beat Tm-only | Confirmed: "adds value" only for Tamil Nadu at designs b and c1 |
| `cost` has no data; availability is not a criterion | Confirmed |
| 60 C basis cites a simulated daytime flow result | Confirmed (Avargani 2021: CFD, 7 h of operation) |
| GRA lacks normalisation (RJ, TN, AS) | Confirmed for the shared function |
| O2 collector uses horizontal irradiance | Confirmed. The O1 simulator also uses horizontal GHI |
| AS regimes C1 and C2 use identical weather | Confirmed (2016, 2020, 2025); the two files are those regimes' medoids |

## 2. Frozen inputs (read-only; SHA-256 first 16)

| Input | Hash |
|---|---|
| RJ `mcdm_full_rankings.csv` | c76486f9bd511143 |
| TN `pcm/mcdm_full_rankings.csv` (primary) | 8373108b41ab5fae |
| UK `pcm/mcdm_full_scores_by_cluster.csv` | 3ff7b22de7c9bf14 |
| AS `mcdm_full_rankings.csv` | 0e3c73e56da4b899 |
| PCM property table (55 products) | 5d3cd0dedb613d91 |

TN no-margin ranking is kept as a labelled post hoc variant. Weather, simulator, capsule model,
designs (a, b, c1, c2), primary metric (auxiliary energy, E_aux), tie threshold delta and bootstrap
are as in `PREREGISTRATION.md` (v2) unless stated here.
Gate: v3 code must first reproduce each state's file Top-3 exactly. If not, stop and report.

## 3. Regimes as places and seasons

- Each grid point gets a district by point-in-polygon. A district's share in a regime is the summed
  point weight. Points cover 87.5 % of population, so "districts covered" means districts with a point.
- Per regime: districts, population share, elevation min/median/max, map.
- Monthly GHI, air temperature, relative humidity and cloudiness (clearness index if no cloud field):
  median and 10th to 90th percentile across points and years. Seasons: DJF, MAM, JJAS, ON.
- A contrast is **stable** if the order of regimes in a state on a variable's monthly median is the
  same in at least 10 of 12 months; otherwise it is **seasonal**.
- Names come from each regime's rank on those variables and elevation, not from the state name.
- Pooled four-state clustering (if D1 = yes) is a comparison only and changes nothing downstream.

## 4. Number of clusters (same protocol in all four states)

- K = 2..12, diagonal-covariance GMM, n_init 10, seed 42, each state's current feature set.
- Report: BIC, AIC, ICL, silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI (500 point
  resamples), spatial-block ARI (500 resamples of 1 x 1 degree blocks).
- **Selection rule:** among K whose smallest cluster has at least 3 points, take the highest
  spatial-block ARI; if several are within 0.05 of it, take the smallest K. BIC, AIC and ICL are
  reported; where the minimum is at K=12, say they did not decide. Other metrics do not decide.
- Ablations at the current K and the rule's K: drop each feature and each feature group; covariance
  diag, tied, spherical, full; 20 seeds. ARI against the full model.
- Flags: point with maximum membership probability < 0.8; regime with < 5 points or < 5 % of points;
  regime with mean bootstrap Jaccard < 0.6. These thresholds are our judgment.
- If the rule's K differs from the current K for any state, stop (D2). Nothing downstream changes.

## 5. Criteria

- Table: criterion, reason, direction, unit, % real / imputed / missing over that regime's candidates,
  link to operating temperature or storage need.
- A criterion with no data at all (cost) is dropped in v3 and listed as a screening note; so is
  availability. Report whether dropping it changes any Top-3.
- Density is not scored on its own next to volumetric latent heat.
- Storage need and melting window are derived from draw, mains and tank temperature, with the
  arithmetic, at 45, 50 and 60 C.

## 6. Commercial specifications

- Set: every material in a Top-3 of any regime, canonical or TN variant, plus any that enters a Top-3
  in a v3 rerun.
- Register fields: maker, datasheet URL, access date, melting and freezing range, latent heat and its
  temperature window, conductivity, cycles tested, compatible containers, supplier in India. Missing
  is written "not found". No maker datasheet means "no commercial datasheet found".
- Where datasheet and database differ, list both and rerun ranking and simulation with the datasheet
  value in a v3 copy.
- Operating check, per regime, design and delivery temperature: share of days with liquid fraction
  >= 0.99 followed within 24 h by <= 0.01; also mean daily melted-and-refrozen fraction.
  **Fails** if the full-cycle share is below 25 % (our judgment).

## 7. Weights

- Schemes: file blend, entropy, CRITIC, equal, prior only, and 5,000 uniform Dirichlet draws.
  GRA is run as in the file and normalised; both are reported.
- Per regime: Top-1 and Top-3 changes, rank acceptability, and rank reversal when each candidate is
  removed, and when each material that failed exactly one feasibility rule is added.
- The blend is not called AHP unless a pairwise matrix is elicited and its CR is reported (D4).
- No scheme is promoted because of its simulation agreement.

## 8. Baselines

- Tm closest to target; highest latent heat in the feasible window; highest volumetric latent heat;
  random feasible; **one PCM for all regimes** = the material feasible in all the compared regimes
  with the best mean consensus rank (within state at design a; all states at design b).
  The simulated-best single PCM is also shown, labelled as an upper bound that uses the answer.
- Measure: regret in E_aux with 95 % bootstrap intervals, against delta.
- "Adds information" over a baseline: baseline regret minus framework regret > delta in more than
  half of a state's regimes. Otherwise "no added value shown", with the number of candidates, the
  spread and delta as the explanation.
- AS C1 and C2 share weather, so they count as one regime in Assam statements.
- Sensitivity, design a: tilted collector (tilt = latitude, south; Erbs diffuse split, isotropic sky).

## 9. Experimental comparison

- Data: Nallusamy experiment as reprinted in Fetsov 2023 section 4.3 and its Fig. 7, digitised;
  digitisation uncertainty stated. Parameters as printed there, checked against the PDF page image.
- Model: the v2 simulator with 10 water nodes and matching PCM nodes, no fitted parameter.
  Main case isothermal melting at 60 C; declared sensitivity: melting over 315 to 334 K.
- Pass: RMSE of water and PCM temperature <= 3 K and stored energy within 10 %. Reported either way.
  A pass would apply to the simulator for this charging test only, never to the ranking.

## 10. Results table

One script writes CSV and LaTeX: regime, districts, dominant conditions, Top PCM (consensus Top-1),
datasheet melting range, suitability score, ranking stability.
Suitability score = that material's TOPSIS closeness under nominal weights, 0 to 1, relative within a
regime only; it may not be the highest closeness in the regime, and such rows are marked. Stability =
Top-3 inclusion and Top-1 retention over 5,000 draws. Flags: fragile (Top-1 retention < 50 %), rarely
melts, no confirmed supplier. No cell is filled by hand or with a placeholder.

## 11. Deviations log

1. delta for delivery-temperature variants and the tilted case is that of the same base design in v2.
2. The v2 simulator has no tempering valve, so the melt-and-refreeze result is identical at 45, 50 and 60 C.
3. The operating check uses the regime medoid only (ten years), designs a and b.
4. No PCM is feasible in all regimes (nor in all Rajasthan regimes), so "one PCM for all regimes" within feasible sets is absent. The simulated-best single material is chosen across all states and is not restricted to feasible ones, so it is not a true upper bound per regime.
5. Experiment comparison: the v2 node equations are re-implemented (flow from the top, so no mixing; checked against run_one). Stored energy is compared at 30, 60 and 90 min from temperatures at the four measured positions with one enthalpy curve; this definition was fixed before the first run. Points digitised by eye.
6. Stability in the results table is the 5,000 uniform Dirichlet draws, not the files' own Monte Carlo.
7. The results table CSV has extra columns (datasheet Top-1, melt share, regret).
8. Some datasheet values come from a maker web page, brochure or poster, not a data sheet; the register says which.

## Decisions taken at freezing (D1 to D5 as recommended)

| Id | Question | Recommendation |
|---|---|---|
| D1 | Also run one pooled four-state clustering? | Yes, as a comparison only |
| D2 | K, if the rule disagrees with the current K | Asked after section 4 runs |
| D3 | Headline delivery temperature | 45 C, matching Objective 2's common plant; show 45, 50, 60. Existing outputs stay as they are |
| D4 | Collect a real pairwise comparison? | No for now; do not call the blend AHP |
| D5 | Download district boundaries (geoBoundaries IND ADM2, simplified GeoJSON, ODbL, size not stated, geoboundaries.org)? | Yes |
