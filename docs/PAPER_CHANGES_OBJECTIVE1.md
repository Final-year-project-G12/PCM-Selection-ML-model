# Proposed changes to conference_paper_CSCT2026/main.tex (not applied)

Line numbers are for the current file. Evidence is in `docs/OBJECTIVE1_REVIEW_RESPONSES.md` and `common_simulation/outputs_v3/`.

## Corrections (statements that the new analysis does not support)

1. **Lines 303-305 and 331-334 (cluster number).** Replace the two different K rules with one: "For all states K was taken as the value with the highest spatial-block ARI among K = 2 to 12 with no cluster below three points (smallest K within 0.05)." It gives the same K (3, 3, 4, 4). Delete "the Bayesian information criterion is lowest at k=5": under the common protocol BIC keeps falling to K = 12 in every state.
2. **Table 'settings', stability column (lines 323-326).** Report spatial-block ARI 0.62 / 0.48 / 0.46 / 0.49, or say that the current bootstrap and subsample figures use different methods. The new bootstrap ARI is 0.83 / 0.61 / 0.69 / 0.65.
3. **Lines 747-748 (limitation ii).** Replace "has not been compared with measurements" (also in the abstract, lines 91-92) with: "In one comparison with published charging data the simulator did not meet the 3 K and 10 % limits set beforehand."
4. **Lines 390-391 (cost).** "No cost data were available, so cost was not used" and remove it from the list of eight criteria (ranks are unchanged).
5. **60 C delivery basis.** Wherever Avargani et al. support it, say it is a CFD study of daytime operation, not a tested overnight discharge.

## Additions

6. One sentence after line 307: 5 of the 45 Uttarakhand locations lie outside the state (12.5 % of its weight).
7. Regime table: replace regime numbers with the data-based names and main districts (`regime_table.csv`).
8. Section on stability: under uniform random weights the nominal Top-1 is retained in more than half of the draws only in Rajasthan regimes 0 and 1.
9. Datasheet sensitivity: with maker values the Top-3 changes in 16 of 17 rankings.
10. Operating check: in the Uttarakhand large plant the PCM rarely completes a melt-freeze cycle (mean 8 % of days).
11. Baselines: keep the present conclusion (no added value over melting point alone) and add the common-plant exception: in Tamil Nadu the consensus beats melting-point-only and random selection in the common plant.
12. Sizing: with 10 % PCM the common plant cannot supply half of the evening demand with any shortlisted material.

## Decide before editing

- Whether the new results table (`results_table.tex`) replaces the present Top-3 table or is added. The page limit probably allows only replacing.
