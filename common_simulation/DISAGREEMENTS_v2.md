# Where paper, docs and files disagree (checked 2026-12-23)

Scope: `main.tex`, root `OBJECTIVE1_*.md`, `docs/` (searched for correlation and validation claims, not
read line by line), the ranking CSVs and `outputs_v2/`. Items 1-4 and 7-10 (main.tex) were applied on 2026-12-23 after this list was written; the docs items are still open.

## Tamil Nadu

| # | Where | Says | Files say |
|---|---|---|---|
| 1 | `main.tex` Table 3 (tab:top3) | Top-1 n-octacosane / PureTemp 60 / PureTemp 60 | Canonical `mcdm_topk_by_cluster.csv`: RT57HC in all 3 regimes. The paper uses the no-margin variant and does not say so |
| 2 | `main.tex` Table 4 (tab:mc) | n-octacosane 99.6/86.2, PureTemp 60 94.9/45.1 and 96.8/55.4 | Canonical: RT57HC 86.5/49.2, 75.2/40.0, 84.2/42.3 |
| 3 | `main.tex` text | Tamil Nadu W = 0.79 to 0.84 | Canonical W = 0.85 / 0.48 / 0.78, so W < 0.6 in six regimes, not five |
| 4 | `main.tex` sim table | rho +0.74 to +0.83 | v1 canonical -0.33 to -0.67; v2 canonical -0.61 to -0.76; v2 no-margin +0.96 to +0.99 |
| 5 | `TAMILNADU_FULL_PIPELINE.md` ~l.425 | rho -0.471 to 0.094 from the legacy script | Legacy script; superseded |
| 6 | `cross_region_results_comparison.md` §5 | rho -0.33 / +0.10 / +0.02 from the legacy script | Legacy script; superseded |

## All states

| # | Where | Says | Files say |
|---|---|---|---|
| 7 | `main.tex` l.640 | PCM adds 0.5 to 6.3 pp solar fraction over "a plain tank of the same size" | v1 added PCM volume to the water tank. At equal total volume the design (a) gain is about half (`outputs_v2/paper_numbers_v2.csv`) |
| 8 | `main.tex` rho tables | Assam +0.88 to +0.94, RJ +0.46 to +0.80, UK +0.10 to +0.36 | v2 design (a): Assam +0.70 to +0.78, RJ +0.47 to +0.80, UK +0.40 to +0.58 |
| 9 | `main.tex` l.645 | Assam GRA is negatively correlated with TOPSIS | Caused by a missing normalisation step in GRA (RJ, TN, Assam code). With it, Assam is +0.38 (`mcdm_audit_gra.csv`) |
| 10 | `main.tex` | Melting point alone ranks as well as consensus in 9 of 14 | 9 of 14 holds only with the TN variant; 10 of 14 canonical (v1). Replace with the v2 regret table |
| 11 | `cross_region_results_comparison.md` §5 | RJ -0.20/-0.17/+0.57; UK five regimes; "in no state does the ranking reliably predict" | Legacy scripts; UK now has four regimes |
| 12 | `cross_region_results_comparison.md` §4 | Assam has no K=3 ranking | `era5-assam/data/processed/mcdm_full_rankings.csv` ranks four regimes (13/13/10/13) |
| 13 | `OBJECTIVE1_CONSOLIDATED_SUMMARY.md` l.125-162 | rho -0.200/-0.168/+0.569 and Assam 0.80-0.92 | Legacy scripts; superseded |
| 14 | `RAJASTHAN_FULL_PIPELINE.md` | rho -0.385/+0.125/-0.097 and -0.200/-0.168/+0.569 | Legacy; already partly marked superseded |
| 15 | `ASSAM_FULL_PIPELINE.md` §9.4 | mean rho 0.242, historical K=4 ranking | Legacy; superseded |
| 16 | `docs/assam/*` | Old negative rho, "NOT PHYSICALLY SUPPORTED", some "validated" wording; several carry a stale banner | No simulator here has been compared with an experiment |

## Downstream (not changed)

- The Assam Objective 2 candidate list was ranked by the legacy Assam physics model, not by MCDM, and
  `assam.yaml` calls it "physics-validated" (`objective2-assam/README.md`). The README already says it is not a validation.
- Assam `assam.yaml` carries `Tm_target_C: 44.0`; current O1 files give 56 C nominal (same README).
- Objective 2 recommendation cards copied into `data/objective1/` quote legacy rho values.
