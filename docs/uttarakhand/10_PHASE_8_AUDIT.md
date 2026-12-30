# 10 — Phase 8 Audit: Explanation & Final Output (Recommendation Cards)

<!-- o1-uniform-2026-12-30 -->
> **Superseded for PCM selection (2026-12-30):** see [Uttarakhand current results](../../docs/uttarakhand/OBJECTIVE1_CURRENT.md). Design basis, PCM pool, ranking, recommendation and simulation numbers below are from the earlier per-state pipeline. Uttarakhand's features and regimes were also rebuilt.

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Uttarakhand:** K = 4 stands under one common rule (spatial-block ARI 0.46). 4 of 4 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 4 of 4 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

> **Note (2026-12-24):** consensus rank 3 is a tie in two clusters. Cluster 2: `n-Hexacosane (C26)`, `Palmitic-stearic acid/Expanded graphite` and `PlusICE A58` (Borda 95). Cluster 3: `Myristic acid (C14)` and `RT57HC` (Borda 103). `mcdm_topk_by_cluster.csv` and the recommendation cards print `Palmitic-stearic acid/Expanded graphite` and `RT57HC`.

**Script**: `09_recommendation_cards.py`

**Status**: **COMPLETE.** The script has been executed and its output `recommendation_cards.md` is generated on disk under `data/processed/pcm/`. All four recommendation cards (K = 4 run, 2026-10) have been produced and verified.

---

## Purpose

> Turns everything Phases 4-6 produced into one recommendation card per cluster — this becomes your
> results section directly (Table 18 in the plan doc). **Pure aggregation script, computes nothing
> new.**

That last sentence is the key property: `09` introduces no new modelling assumption. Every number
on a card traces to `05`, `07` or `08`.

## Inputs and the early-exit guard

```python
PROFILE_FILE   = data/processed/clustering/cluster_profiles_uttarakhand.csv     # from 05
ASSIGN_FILE    = data/processed/clustering/cluster_assignments_uttarakhand.csv  # from 05
TOPK_FILE      = data/processed/pcm/mcdm_topk_by_cluster.csv                    # from 08
SURVIVORS_FILE = data/processed/pcm/feasibility_survivors_by_cluster.csv        # from 07

for f in (PROFILE_FILE, ASSIGN_FILE, TOPK_FILE, SURVIVORS_FILE):
    if not f.exists():
        print(f"\n  ERROR: {f} not found — run the earlier phase scripts first.")
        return
```

All four are checked **before** anything is written, so a missing input produces a clear message
and **no partial output** — a design point `README.md` calls out explicitly:

> `09_recommendation_cards.py` reads four files at once … and exits early with a clear "run the
> earlier phase scripts first" message if any are missing — no partial output gets written.

## Output

`data/processed/pcm/recommendation_cards.md` — one markdown section per cluster, written with
`OUT_FILE.write_text("\n".join(lines), encoding="utf-8")`.

## Card structure (per cluster)

| Element | Source | Notes |
|---|---|---|
| Heading `## Cluster {cid}` | `cluster_profiles` | iterated `sort_values("cluster_id")` |
| **Points in regime** | `prof["n_points"]` | |
| **Population covered** | `prof["total_population_covered"]` | printed only if non-NaN |
| **Approx. medoid point** | computed from `cluster_assignments` | nearest member to the cluster's mean lat/lon |
| **Climate signature table** | `cluster_profiles`, `SIGNATURE_DISPLAY` list | population-weighted means, 3 dp |
| **Derived targets** | `prof["Tm_target_C_regime_capped"]` (falls back to `Tm_target_C`), `prof["L_required_kJ_per_kg"]` | capped value used since 2026-10 |
| **Candidates screened** | `(survivors[cluster]["passes_all"]).sum()` | **correctly filters on `passes_all`** |
| **Top-3 PCM table** | `mcdm_topk_by_cluster` | rank, name, family, Tm, latent heat, TOPSIS, GRA |
| **Kendall's W + interpretation** | `cluster_top["kendall_w"].iloc[0]` | thresholded, see below |
| **Caveats** | hard-coded text | see below |

`SIGNATURE_DISPLAY = ["GHI_daily_kWh", "Ta_mean", "DTR", "kt_mean", "cloudy_frac", "CCI", "HDD18",
"CDD24", "RH_mean", "HSI", "monsoon_index"]` — 11 of the 18 signature indices, chosen for
readability. Any column absent or NaN in the profile row is silently skipped.

### The medoid computation, and a fixed bug

```python
medoid = members.loc[(members[["lat", "lon"]]
                       - members[["lat", "lon"]].mean()).pow(2).sum(axis=1).idxmin()]
```

The in-code comment records a real defect that was found and fixed:

> `.loc[]`, not `.iloc[]` — `idxmin()` returns members' original ROW LABEL (inherited from the
> un-reset `assign` dataframe this was boolean-filtered from), not a 0..len(members)-1 position.
> Using `.iloc[]` here throws IndexError as soon as that label happens to exceed len(members),
> which is exactly what you hit.

This is the only bug-fix history recorded anywhere in the Uttarakhand pipeline's code comments, and
it is worth citing as evidence of the project's self-audit process. Note the label "**Approx.**
medoid": this is the member nearest the cluster's **geographic centroid**, not a medoid in the
climate-signature space.

### Kendall's W interpretation thresholds

```python
agreement_note = ("strong agreement"                                            if kw >= 0.8 else
                  "moderate agreement — discuss the disagreement"               if kw >= 0.6 else
                  "weak agreement — this regime's PCM choice is genuinely ambiguous")
```

This matches `08_mcdm_ranking.py`'s own 0.6 threshold for printing its `[NOTE]` block.

**Current Kendall's W values across the 4 clusters** (four-method stack, K = 4 run — see
`08_PHASE_6_AUDIT.md`):
- **Cluster 0**: $W = 0.796$ (moderate agreement)
- **Cluster 1**: $W = 0.796$ (moderate agreement)
- **Cluster 2**: $W = 0.782$ (moderate agreement)
- **Cluster 3**: $W = 0.842$ (strong agreement)

All four values are comfortably above `08`'s own 0.6 "ambiguous regime" threshold, so the `[NOTE]`
block does not fire for any cluster in the current run — a materially healthier agreement picture
than the old pooled TOPSIS-vs-GRA $\rho = -0.930$ of the earlier two-method run.

### Empty-Top-3 branch

If a cluster has no ranked candidates, the card prints:

> **No ranked candidates** — this cluster had <2 feasibility survivors. Widen the PCM database or
> relax the melting window for this Tm_target before finalising.

This branch did not fire: all four clusters have 29–30 survivors.

### Caveats block (hard-coded, printed on every card)

> **Caveats:** thermal conductivity / density / specific heat not reported in the source data for
> the literature-added candidates (see `06_build_pcm_database.py`); cycling and corrosion vetoes
> only partially applied (see `07_feasibility_filter.py`'s docstring for what wasn't checked yet).

Both halves are accurate but the first **understates the scope**. The verified imputation footprint
(`07_PHASE_5_AUDIT.md`) is that **618 of 1,045 flagged property cells across the whole 55-row
database are MICE-RF-PMM estimates, and all 55 rows carry at least one imputed property** — not
just "the literature-added candidates". Specifically: `TC_liquid` imputed in 34/55 rows,
`TC_solid` in 39/55, `cycles_tested` in 48/55, `Tm_freezing` (→ `supercooling_K`) in 29/55,
`density_solid` in 14/55. Three of the five MCDM criteria rest substantially on estimated values.

The database carries `any_property_imputed` and `n_properties_imputed` per row precisely so a card
could state this exactly, and `08`'s output carries `cycles_confidence_imputed` per candidate.
**Neither is read by `09`.** Surfacing them per recommended PCM would be a small change with real
explainability value.

## Output Summary per Recommendation Card

Read directly from the current `data/processed/pcm/recommendation_cards.md` (K = 4 run, 2026-10):

| Field | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|---|
| Points in regime | 10 | 23 | 9 | 3 |
| Population covered | 3,700,876 | 3,993,013 | 2,451,044 | 330,780 |
| Approx. medoid point | UKP_0014 | UKP_0029 | UKP_0025 | UKP_0041 |
| `Tm_target_C` (as used by `07`/`08`) | 57.00 °C | 57.00 °C | **56.51 °C** | **55.16 °C** |
| `L_required` | 118 kJ/kg | 132 kJ/kg | 138 kJ/kg | 178 kJ/kg |
| Feasibility survivors | 29 | 29 | 29 | 30 |
| **Top-1 PCM** | PureTemp 58 | PureTemp 58 | PureTemp 58 | **PureTemp 53** |
| **Top-2 PCM** | n-Octacosane (C28) | n-Octacosane (C28) | savE® OM55 | **n-Hexacosane (C26)** |
| **Top-3 PCM** | PlusICE A58 | PlusICE A58 | n-Hexacosane (C26) | **Myristic acid (C14)** |
| Kendall's W | 0.796 | 0.796 | 0.782 | 0.842 |

**The high-elevation Cluster 3 names PureTemp 53 as its #1**; Clusters 0-2 share PureTemp 58, and
Cluster 2 differs from Clusters 0/1 only in its Top-2/3. **Clusters 0 and 1 receive identical
cards apart from the climate block** — same survivors, same Top-3, same W.

> **Fixed 2026-10:** the card's "Derived targets" line used to print the Phase 3 constant
> `Tm_target_C` (57.0 °C for every cluster) even though `07`/`08` filter and rank against `07b`'s
> regime-capped value. It now prints `Tm_target_C_regime_capped` when present, so Clusters 2 and 3
> show the 56.51 / 55.16 °C they were actually ranked with.

> **Medoid mismatch (open).** The card's "Approx. medoid point" (the member nearest the cluster's
> mean lat/lon) is not the same point `10_physics_validation.py` simulates as the
> cluster medoid (UKP_0001 / UKP_0004 / UKP_0002 / UKP_0023). Both are valid "representative
> points", but a write-up quoting both should say they are computed differently.

## The finding a Phase 8 write-up must carry

`08_mcdm_ranking.py` detects the degeneracy and prints it, but **`09` does not propagate it into
the cards.** In the old K = 5 run a reader of `recommendation_cards.md` saw five cards with the
same top pick and no explanation of why; in the K = 4 run three of four cards share a top pick,
still without explanation. The `[FINDING]` text from `08` — and the two honest reporting options it
offers — belongs in the cards, or at minimum in the paper section built from them:

> Every cluster's #1 PCM is identical (`RT60`). This is a direct consequence of `Tm_target` being
> held constant across all clusters (plan v3.0 Section 6.3's design rule) combined with every
> candidate's latent heat comfortably clearing `L_required` in every cluster. **It is NOT a bug.**

*(Quote from the old K = 5 two-method run.)*

**RESOLVED (2026-09) — this quote's own claim ("NOT a bug") was wrong.** It WAS a bug, just not in
`Tm_target`'s constancy itself: `07b_charging_feasibility.py`'s regime-dependent Tm cap (designed
specifically to break this degeneracy) had a normalization error that made it a no-op regardless of
how it was run. Fixed — in the K = 4 run the high-elevation Cluster 3 gets a genuinely different
#1 (PureTemp 53, `Tm_target` = 55.16 °C), Cluster 2 shares PureTemp 58 with a differentiated
Top-2/3, and Clusters 0 and 1 share an identical Top-3. Current `recommendation_cards.md` reflects
this partially-differentiated result.

## Dependencies

`pandas` only. No numerical or plotting libraries — consistent with "pure aggregation script,
computes nothing new."

## Validation

| Check | Result |
|---|---|
| All four inputs present before writing | **Implemented** — early exit, no partial output |
| `passes_all` correctly filtered for the survivor count | **Yes** — `09` is one of the few consumers that does this correctly |
| Medoid index bug | **Found and fixed**, with the reason recorded in-code |
| Cluster-ID consistency across the four inputs | **Not checked.** There is no provenance or fingerprint check; `09` joins on `cluster_id` and trusts it. |
| NaN-safe profile printing | **Yes** — `prof[col] == prof[col]` guards, and a `total_population_covered` NaN guard |
| Output committed | **No** |

## Problems / risks

1. **The output is not committed**, so the actual card content — and in particular the per-cluster
   Kendall's W and `L_required` values — cannot be verified from this repository. These are the two
   numbers most needed for a results section.
2. **No cross-phase provenance check.** `09` joins `cluster_profiles`, `cluster_assignments`,
   `mcdm_topk` and `feasibility_survivors` on `cluster_id` with no verification that they came from
   the same `05` run. Because `05_cluster_uttarakhand.py` has **no canonical cluster relabelling**
   (see `06_PHASE_4_AUDIT.md`), a re-run of `05` that picks (or is overridden to) a different K, a changed signature
   matrix, or a different sklearn version can permute cluster IDs and silently produce cards that
   mix regimes. `README.md` warns about the ordering ("if you re-run `05` … re-run `06`→`09` again
   too, or your PCM rankings will be filtered against a stale set of clusters") but nothing
   enforces it.
3. **The caveat text understates the imputation scope** — "the literature-added candidates" versus
   the verified reality that all 55 rows carry at least one imputed property and three of the five
   MCDM criteria rest substantially on estimates.
4. **`any_property_imputed`, `n_properties_imputed` and `cycles_confidence_imputed` are available
   per candidate and are not surfaced** on the cards.
5. **~~The identical-#1 finding is not propagated~~ from `08`'s console output into the cards** —
   moot for Cluster 3, which has a genuinely different #1; still applies to Clusters 0-2's shared
   pick (and Clusters 0/1's fully identical Top-3), which the cards still don't explain.
6. **Borda ties were common in the old two-method run** (two candidates sharing rank 1); the
   four-method K = 4 run has a single #1 in every cluster, but the cards still render
   `consensus_rank` without any margin, so a near-tie would not be visible.
7. **No analytical criterion-contribution breakdown.** `mcdm_full_scores_by_cluster.csv` is written
   by `08` precisely so a card can show per-criterion contributions — `08`'s docstring says "keep
   this — it's what a recommendation card's 'criterion contributions' field needs" — but `09`
   never reads that file.
8. **~~Phase 7 results have no slot on the card, because Phase 7 does not exist.~~ RESOLVED —
   Phase 7 exists and has been run** (`10_physics_validation.py`, see `09_PHASE_7_AUDIT.md`), but
   `09_recommendation_cards.py` still doesn't read its output, so the physics-validation Spearman
   rho and solar-fraction result still have no slot on the card — this specific gap (no Phase-7 slot
   on the card) remains, just for a different reason than "Phase 7 doesn't exist."

## Status

**CODE COMPLETE, OUTPUT REGENERATED (2026-09) against all current fixes.** The script is well
constructed: it validates all inputs up-front, refuses to write partial output, correctly filters on
`passes_all`, handles NaNs, and carries a recorded bug fix. Its shortcomings are still all about
what it does *not* say — the imputation scope, why Clusters 0-2 share a pick, and the
per-criterion/physics-validation contributions it has the data for but doesn't surface on the
card.
