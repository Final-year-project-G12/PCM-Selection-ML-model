# Superseded — historical record

<!-- o1-review-2026-12-24 -->
> **Review note, 2026-12-24.** Newer checks qualify parts of this file; see [OBJECTIVE1_REVIEW_RESPONSES.md](../../docs/OBJECTIVE1_REVIEW_RESPONSES.md). Numbers below this note are the record of their own date and were not recomputed here.
>
> - **Rajasthan:** K = 3 stands under one common rule (spatial-block ARI 0.62). 1 of 3 regimes keep their Top-1 in under half of random-weight draws. Maker data-sheet values change the Top-3 in 2 of 3 regimes. In the common plant the consensus Top-1 adds no information over any baseline.
> - The tank simulator failed the one comparison with published experimental charging data, so simulation agreement is model-to-model only.
<!-- /o1-review -->

This was a progress tracker for the retired `plotting/` folder. It listed scripts
as "TODO / BLOCKED" and "READY TO IMPLEMENT" against a plan that has since been
completed by a different implementation.

**Current status of the Rajasthan plot set lives in
[`../PLOTSV2/PLOTS_GUIDE.md`](../PLOTSV2/PLOTS_GUIDE.md).** All 13 objective-1
plots, 4 verification suites, 2 phase suites and 8 comparison plots generate.

The one architectural idea from this document that PLOTSV2 kept is the
**verification-block pattern** — each script loads its inputs, checks the required
columns exist, compares key metrics against audit-documented baselines and prints
PASS/WARN/INFO rather than failing silently. `09_mcdm_vs_physics_agreement.py` is
the clearest surviving example: it checks per-cluster Spearman ρ against both the
audit values and the stored `spearman_rho_by_cluster_rajasthan.csv`.

Provenance/staleness detection also survived: every downstream CSV carries
`upstream_cluster_profile_fingerprint`, and a mismatch against
`cluster_profiles_rajasthan.csv` means the plots are stale (`PLOTS_GUIDE.md` §6).

See [`README.md`](README.md) for why this folder was retired.
