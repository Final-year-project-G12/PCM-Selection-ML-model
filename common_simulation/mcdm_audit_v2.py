"""MCDM audit (PREREGISTRATION.md section 8a). Read-only on all rankings; writes to outputs_v2/.

The ranking functions are taken verbatim from each state's 08_mcdm_ranking.py (definitions only,
extracted with ast so the scripts' file outputs never run). The single change in the v2 copy is
GRA normalisation for Rajasthan, Tamil Nadu and Assam. Run after run_v2.py.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_v2

ROOT = run_v2.ROOT
OUT = run_v2.OUT
FUNCS = {"topsis", "promethee_ii", "vikor", "gra", "borda_count", "_direction", "entropy_weights",
         "blended_weights", "reweight_corrosion_for_cluster", "gaussian_tm_fitness", "rank_cluster",
         "vikor_compromise_check", "borda_from_ranks"}
CONSTS = {"CRITERIA", "CRITERIA_TYPE", "LITERATURE_WEIGHTS_TABLE13", "PROMETHEE_Q_K", "PROMETHEE_P_K",
          "LAMBDA_BLEND", "USE_THERMAL_MARGIN", "NEAR_ZERO_IDEAL_COST_CRITERIA", "ENTROPY_CAP_MULT",
          "GRA_ZETA", "AHP_PRIOR", "ENTROPY_AHP_LAMBDA", "VIKOR_V", "PROMETHEE_Q", "PROMETHEE_P", "SIGMA_TM",
          "SIGMA_TM_LOWER_K", "SIGMA_TM_UPPER_K", "SIGMA_TM_K"}
CODE = {("rajasthan", "canonical"): "era5-rajasthan/08_mcdm_ranking.py",
        ("assam", "canonical"): "era5-assam/08_mcdm_ranking.py",
        ("tamilnadu", "canonical"): "era5-tamilnadu/08_mcdm_ranking.py",
        ("tamilnadu", "no_margin_posthoc"): "era5-tamilnadu/08_mcdm_ranking_no_thermal_margin.py",
        ("uttarakhand", "canonical"): "era5-uttarakhand/08_mcdm_ranking.py"}


def load_defs(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    keep = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in FUNCS:
            keep.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(e, ast.Name) and e.id in CONSTS
                                               for t in n.targets for e in ast.walk(t)):
            keep.append(n)
        elif isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "USE_THERMAL_MARGIN":
            keep.append(n)
    ns = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=keep, type_ignores=[]), rel, "exec"), ns)
    return ns


def gra_fixed(ns, matrix, weights, rho=0.5):
    """Same as the script's gra() but with the missing step: direction-aware min-max scaling."""
    Z = matrix.copy().astype(float)
    for c in Z.columns:
        lo, hi = Z[c].min(), Z[c].max()
        good = hi if ns["CRITERIA_TYPE"][c] == "benefit" else lo
        Z[c] = 1.0 - (Z[c] - good).abs() / (hi - lo) if hi > lo else Z[c] * 0 + 1.0
    xi = rho / ((1.0 - Z) + rho)
    return pd.Series({i: np.mean([weights[c] * xi.loc[i, c] for c in Z.columns if pd.notna(xi.loc[i, c])])
                      for i in Z.index})


def ranks(score, ascending=False):
    return score.rank(ascending=ascending, method="min")


def consensus(ns, m, w, tm, fixed_gra):
    cols = list(m.columns)
    r = {"topsis": ranks(ns["topsis"](m, w)),
         "gra": ranks(gra_fixed(ns, m, w) if fixed_gra else ns["gra"](m, w)),
         "promethee": ranks(ns["promethee_ii"](m, w, tm if "Tm_fitness" in cols else {})),
         "vikor": ranks(ns["vikor"](m, w)[0], ascending=True)}
    b = ns["borda_count"](r).reindex(m.index)
    r["consensus"] = ranks(b)
    return r


def renorm(w, cols):
    s = sum(w[c] for c in cols)
    return {c: w[c] / s for c in cols}


def cluster_variants(state, ranking, ns, g, target, hsi, hsi_range):
    """Return {variant: consensus rank Series indexed by PCM} plus the method ranks."""
    if state == "uttarakhand":
        res = ns["rank_cluster"](g).set_index("name")
        out = {"file_method": res["consensus_rank"].astype(float)}
        crit = ns["CRITERIA"]
        base_prior = dict(ns["AHP_PRIOR"])
        for vname, prior, lam, use in [
                ("entropy_only", base_prior, 1.0, crit), ("priors_only", base_prior, 0.0, crit),
                ("equal_weights", {c: 1.0 for c in crit}, 0.0, crit),
                ("no_Tm", base_prior, ns["ENTROPY_AHP_LAMBDA"], [c for c in crit if c != "f_Tm"]),
                ("Tm_only_criterion", base_prior, 0.0, ["f_Tm"])]:
            ns2 = load_defs(CODE[(state, ranking)])
            ns2.update(AHP_PRIOR={c: prior[c] for c in use}, CRITERIA=use, ENTROPY_AHP_LAMBDA=lam)
            out[vname] = ns2["rank_cluster"](g).set_index("name")["consensus_rank"].astype(float)
        methods = {m: res[f"{m}_rank"].astype(float) for m in ("topsis", "gra", "promethee", "vikor")}
        return out, methods, methods

    crit = list(ns["CRITERIA"])
    g = g.set_index("pcm_id")
    m = g[[f"crit_{c}" for c in crit]]
    m.columns = crit
    stored = {c: float(g[f"weight_{c}"].iloc[0]) for c in crit}
    tm = {i: (g.loc[i, "Tm_C"], target) for i in g.index}
    base = consensus(ns, m, stored, tm, False)
    fix = consensus(ns, m, stored, tm, True)
    ent = ns["entropy_weights"](m)
    prior = ns["reweight_corrosion_for_cluster"](ns["LITERATURE_WEIGHTS_TABLE13"], hsi, *hsi_range)
    equal = {c: 1.0 / len(crit) for c in crit}
    rest = [c for c in crit if c != "Tm_fitness"]
    out = {"file_method": base["consensus"], "gra_fixed": fix["consensus"],
           "entropy_only": consensus(ns, m, ent, tm, True)["consensus"],
           "priors_only": consensus(ns, m, prior, tm, True)["consensus"],
           "equal_weights": consensus(ns, m, equal, tm, True)["consensus"],
           "no_Tm": consensus(ns, m[rest], renorm(stored, rest), tm, True)["consensus"],
           "Tm_only_criterion": consensus(ns, m[["Tm_fitness"]], {"Tm_fitness": 1.0}, tm, True)["consensus"]}
    return out, base, fix


def hand_check(state, ns, g, target):
    """Step-by-step GRA for one small regime, so the normalisation error can be checked by hand."""
    crit = list(ns["CRITERIA"])
    g = g.set_index("pcm_id")
    m = g[[f"crit_{c}" for c in crit]]
    m.columns = crit
    ref = pd.Series({c: m[c].max() if ns["CRITERIA_TYPE"][c] == "benefit" else m[c].min() for c in crit})
    diff = (m - ref).abs()
    rows = [dict(criterion=c, smallest_value=m[c].min(), largest_value=m[c].max(),
                 largest_raw_difference=diff[c].max()) for c in crit if m[c].notna().any()]
    t = pd.DataFrame(rows)
    dmax = float(diff.max().max())
    xi = (float(diff.min().min()) + 0.5 * dmax) / (diff + 0.5 * dmax)
    t["xi_lowest"] = [xi[c].min() for c in t.criterion]
    t["xi_highest"] = [xi[c].max() for c in t.criterion]
    return t, dmax


def main():
    cands = pd.read_csv(OUT / "candidates.csv")
    summ = pd.read_csv(OUT / "summary.csv")
    rows, agree, repro, hand = [], [], [], None
    for (state, ranking), rel in CODE.items():
        ns = load_defs(rel)
        f = run_v2.v1run.FILES[state]
        d = ROOT / f["d"]
        rank_file = run_v2.TN_SECONDARY if ranking != "canonical" else f["rank"]
        full = pd.read_csv(d / rank_file)
        if "passes_all" in full.columns:
            full = full[full["passes_all"] == True]  # noqa: E712
        targets = run_v2.targets(state)
        prof = pd.read_csv(d / f["prof"]).set_index("cluster_id") if f["prof"] else None
        hsi_range = (prof["HSI_sunrise"].min(), prof["HSI_sunrise"].max()) if prof is not None else None
        for cid, g in full.groupby("cluster_id"):
            hsi = prof.loc[cid, "HSI_sunrise"] if prof is not None else None
            variants, base, fix = cluster_variants(state, ranking, ns, g, float(targets[cid]), hsi, hsi_range)
            key = "pcm_id" if "pcm_id" in g.columns else "name"
            filed = g.set_index(key)["consensus_rank"].astype(float)
            repro.append(dict(state=state, ranking=ranking, cluster_id=cid, n=len(g),
                              max_rank_difference_from_file=float(
                                  (variants["file_method"].reindex(filed.index) - filed).abs().max())))
            gr_b = spearmanr(base["gra"].sort_index(), base["topsis"].sort_index())[0]
            gr_f = spearmanr(fix["gra"].sort_index(), fix["topsis"].sort_index())[0]
            agree.append(dict(state=state, ranking=ranking, cluster_id=cid, n=len(g),
                              rho_gra_topsis_file=gr_b, rho_gra_topsis_fixed=gr_f))
            if state == "rajasthan" and cid == 0:
                hand = hand_check(state, ns, g, targets[cid])
            top3_file = set(filed.sort_values(kind="stable").index[:3])
            for vname, rk in variants.items():
                top3 = set(rk.sort_values(kind="stable").index[:3])
                for design in ("a", "b"):
                    s = summ[(summ.state == state) & (summ.cluster_id == cid) & (summ.design == design)
                             & (summ.variant == "main")].set_index("pcm")["aux_kWh"]
                    aux = s.reindex(rk.index)
                    rows.append(dict(state=state, ranking=ranking, cluster_id=cid, design=design, variant=vname,
                                     rho=spearmanr(-rk, -aux)[0] if rk.nunique() > 1 else np.nan,
                                     regret_kWh=aux[rk == rk.min()].mean() - aux.min(),
                                     top3_kept_vs_file=len(top3 & top3_file), top1="; ".join(rk.index[rk == rk.min()])))
    pd.DataFrame(rows).to_csv(OUT / "mcdm_audit_variants.csv", index=False)
    pd.DataFrame(agree).to_csv(OUT / "mcdm_audit_gra.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT / "mcdm_audit_reproduction.csv", index=False)
    hand[0].assign(global_dmax=hand[1]).to_csv(OUT / "mcdm_audit_gra_hand_rj0.csv", index=False)

    # thermal margin: what the simulation shows about melting point in Tamil Nadu, design (a)
    tm = summ[(summ.state == "tamilnadu") & (summ.design == "a") & (summ.variant == "sweep")].copy()
    tm["Tm_C"] = tm.pcm.str[2:].astype(int)
    tm[["cluster_id", "Tm_C", "aux_kWh", "latent_kWh", "solar_fraction"]].sort_values(
        ["cluster_id", "Tm_C"]).to_csv(OUT / "tn_melting_point_physics.csv", index=False)

    v = pd.DataFrame(rows)
    print(pd.DataFrame(repro).groupby(["state", "ranking"]).max_rank_difference_from_file.max())
    print(pd.DataFrame(agree).round(2).to_string(index=False))
    print(v.groupby(["state", "ranking", "design", "variant"])[["rho", "regret_kWh", "top3_kept_vs_file"]]
          .mean().round(2).to_string())
    print(hand[0].round(3).to_string(index=False), "\nglobal dmax", hand[1])


if __name__ == "__main__":
    main()
