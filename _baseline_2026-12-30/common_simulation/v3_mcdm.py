"""PREREGISTRATION_v3 sections 5 and 7: criteria coverage, weights, rank stability.

Each state's own criteria-matrix and weight functions are loaded from its 08 script (definitions
only). The four ranking methods are re-written in numpy so that thousands of weight vectors can be
ranked at once; `reproduce()` checks them against every filed rank before anything else is used.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import mcdm_audit_v2 as audit
import v3_common as c

N_DRAWS = 5000
SEED = 20261224
EXTRA = {"build_criteria_matrix", "cycles_confidence", "load_rich_pcm_properties", "literature_rich_properties"}
audit.FUNCS |= EXTRA
PROP = pd.read_csv(c.ROOT / "PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv")
UK_FLAGS = ["pass_melting_window", "pass_absolute_band", "pass_latent_heat", "pass_cycling",
            "pass_supercooling", "pass_corrosion"]


class Regime:
    """One state regime under one ranking. `overrides` maps PCM name -> {column: value}."""

    def __init__(self, state, cid, ranking="canonical", overrides=None):
        self.state, self.cid, self.ranking = state, int(cid), ranking
        self.uk = state == "uttarakhand"
        self.rel = audit.CODE[(state, ranking)]
        self.ns = audit.load_defs(self.rel)
        d = c.data_dir(state)
        rank_file = audit.run_v2.TN_SECONDARY if ranking != "canonical" else c.FILES[state]["rank"]
        filed = pd.read_csv(d / rank_file)
        filed = filed[filed.cluster_id == cid]
        if self.uk:
            filed = filed.assign(pcm_id=filed["name"])
            feas = pd.read_csv(d / "pcm" / "feasibility_survivors_by_cluster.csv")
            self.pool = feas[feas.cluster_id == cid].assign(pcm_id=lambda x: x["name"]).reset_index(drop=True)
            self.survivors = self.pool.index[self.pool.passes_all.astype(bool)]
            self.near = self.pool.index[(~self.pool[UK_FLAGS].astype(bool)).sum(axis=1) == 1]
            self.filed = filed[filed.passes_all.astype(bool)].set_index("pcm_id")
            self.target = float(self.pool.Tm_target_C.iloc[0])
        else:
            prof = pd.read_csv(d / c.FILES[state]["prof"]).set_index("cluster_id")
            self.prof, self.l_required = prof.loc[cid], float(prof.loc[cid, "L_required_kJ_per_kg"])
            self.target = float(prof.loc[cid, "Tm_target_capped_C"])
            self.hsi = (prof.HSI_sunrise.min(), prof.HSI_sunrise.max())
            sdir = d / "pcm" if state == "tamilnadu" else d
            surv = pd.read_csv(sdir / "feasibility_survivors_by_cluster_kappa_calibrated.csv")
            surv = surv[surv.cluster_id == cid]
            if "pcm_id" not in surv.columns:  # Tamil Nadu names the column "name"
                surv = surv.rename(columns={"name": "pcm_id"})
            self.ns["PCM_MANUFACTURER_CSV"] = c.ROOT / "PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv"
            rich = pd.concat([self.ns["load_rich_pcm_properties"](), self.ns["literature_rich_properties"]()],
                             ignore_index=True, sort=False)
            self.pool = surv.merge(rich, on=["pcm_id", "family"], how="left",
                                   suffixes=("", "_rich")).reset_index(drop=True)
            flags = [x for x in self.pool.columns if len(x) > 2 and x[0] == "c" and x[1].isdigit() and x[2] == "_"]
            self.flags = flags
            self.survivors = self.pool.index[self.pool.survives_all.astype(bool)]
            self.near = self.pool.index[(self.pool[flags] == "fail").sum(axis=1) == 1]
            self.filed = filed.set_index("pcm_id")
        for name, vals in (overrides or {}).items():
            for col, v in vals.items():
                if col in self.pool.columns:
                    self.pool.loc[self.pool.pcm_id == name, col] = v
        self.names = self.pool.loc[self.survivors, "pcm_id"].tolist()
        self.crit = list(self.ns["CRITERIA"])

    # ------------------------------------------------------------ matrices and weights
    def matrix(self, rows=None):
        """(names, raw criteria matrix, Tm array, matrix the methods rank)."""
        g = self.pool.loc[self.survivors if rows is None else rows]
        names, tm = g.pcm_id.tolist(), g.Tm_C.values.astype(float)
        if self.uk:
            raw = g.reindex(columns=self.crit).copy()
            raw["f_Tm"] = self.ns["gaussian_tm_fitness"](tm, self.target)
            med = raw.cycles_confidence.median()
            raw["cycles_confidence"] = raw.cycles_confidence.fillna(med if med == med else 0.5)
            x = raw[self.crit].values.astype(float)
            lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
            m = np.where(hi > lo, (x - lo) / np.where(hi > lo, hi - lo, 1), 0.5)
            return names, raw[self.crit].set_axis(names), tm, np.nan_to_num(m)
        raw = self.ns["build_criteria_matrix"](g, self.target, self.l_required)[self.crit].astype(float)
        return names, raw, tm, raw.values

    def prior(self):
        if self.uk:
            p = self.ns["AHP_PRIOR"]
        else:
            p = self.ns["reweight_corrosion_for_cluster"](self.ns["LITERATURE_WEIGHTS_TABLE13"],
                                                          self.prof.HSI_sunrise, *self.hsi)
        w = np.array([p[k] for k in self.crit])
        return w / w.sum()

    def file_weights(self):
        w = np.array([float(self.filed[f"weight_{k}"].iloc[0]) for k in self.crit])
        return w

    def has_data(self, raw):
        return raw.notna().sum().values >= 2

    def schemes(self, raw, m):
        ok = self.has_data(raw)
        if self.uk:
            ent = self.ns["entropy_weights"](m)
        else:
            e = self.ns["entropy_weights"](raw)
            ent = np.array([e[k] for k in self.crit])
        prior = np.where(ok, self.prior(), 0.0)
        return {"file_blend": self.file_weights(), "entropy": np.asarray(ent, float),
                "critic": critic(raw, self.ns_types(), ok), "equal": ok / ok.sum(),
                "prior_only": prior / prior.sum()}

    def ns_types(self):
        if self.uk:
            return np.ones(len(self.crit))
        return np.array([1.0 if self.ns["CRITERIA_TYPE"][k] == "benefit" else -1.0 for k in self.crit])

    # ------------------------------------------------------------ ranking
    def rank(self, W, rows=None, fixed_gra=False):
        """W: (draws, criteria). Returns dict of rank arrays (draws, candidates) and TOPSIS scores."""
        names, raw, tm, m = self.matrix(rows)
        W = np.atleast_2d(W)
        if self.uk:
            s = uk_scores(m, W, self.ns["GRA_ZETA"], self.ns["VIKOR_V"], self.ns["PROMETHEE_Q"],
                          self.ns["PROMETHEE_P"])
        else:
            s = raw_scores(m, W, self.ns_types(), tm, self.target, self.crit.index("Tm_fitness"),
                           self.ns["PROMETHEE_Q_K"], self.ns["PROMETHEE_P_K"], fixed_gra)
        r = {k: minrank(-v if k != "vikor" else v) for k, v in s.items()}
        n = m.shape[0]
        borda = sum((n - x) for x in r.values()) + (len(r) if self.uk else 0)
        r["consensus"] = minrank(-borda)
        return names, r, s["topsis"]


def minrank(v):
    return rankdata(np.round(v, 12), method="min", axis=1)


def critic(raw, types, ok):
    x = raw.values.astype(float)
    w = np.zeros(x.shape[1])
    idx = [j for j in range(x.shape[1]) if ok[j] and np.nanmax(x[:, j]) > np.nanmin(x[:, j])]
    z = x[:, idx]
    z = np.where(np.isnan(z), np.nanmedian(z, axis=0), z)
    z = (z - z.min(axis=0)) / (z.max(axis=0) - z.min(axis=0))
    z = np.where(types[idx] > 0, z, 1 - z)
    r = np.corrcoef(z, rowvar=False)
    info = z.std(axis=0, ddof=1) * (1 - r).sum(axis=1)
    w[idx] = info / info.sum()
    return w


def uk_scores(m, W, zeta, v, q, p):
    V = m[None] * W[:, None, :]
    dp = np.sqrt(((V - V.max(axis=1, keepdims=True)) ** 2).sum(axis=2))
    dm = np.sqrt(((V - V.min(axis=1, keepdims=True)) ** 2).sum(axis=2))
    delta = np.abs(m - m.max(axis=0))
    xi = (delta.min() + zeta * delta.max()) / (delta + zeta * delta.max() + 1e-12)
    d = m[:, None, :] - m[None, :, :]
    pref = np.where(d > 0, np.clip((np.abs(d) - q) / (p - q + 1e-12), 0, 1), 0.0)
    flow = (pref.sum(axis=1) - pref.sum(axis=0)) / max(len(m) - 1, 1)
    span = np.where(m.max(axis=0) == m.min(axis=0), 1e-12, m.max(axis=0) - m.min(axis=0))
    gap = W[:, None, :] * ((m.max(axis=0) - m) / span)[None]
    S, R = gap.sum(axis=2), gap.max(axis=2)
    norm = lambda a: (a - a.min(axis=1, keepdims=True)) / (np.ptp(a, axis=1, keepdims=True) + 1e-12)
    return {"topsis": dm / (dp + dm + 1e-12), "gra": W @ xi.T, "promethee": W @ flow.T,
            "vikor": v * norm(S) + (1 - v) * norm(R)}


def raw_scores(m, W, types, tm, target, j_tm, q, p, fixed_gra):
    n, J = m.shape
    real = ~np.isnan(m)
    col = real.any(axis=0)
    fill = np.where(real, m, 0.0)
    hi = np.where(col, np.nanmax(np.where(col, m, 0.0), axis=0), np.nan)
    lo = np.where(col, np.nanmin(np.where(col, m, 0.0), axis=0), np.nan)
    best, worst = np.where(types > 0, hi, lo), np.where(types > 0, lo, hi)

    # TOPSIS with vector normalisation
    norm = np.sqrt((fill ** 2).sum(axis=0))
    Rm = np.where(real & (norm > 0), m / np.where(norm > 0, norm, 1), np.nan)
    V = Rm[None] * W[:, None, :]
    rv = ~np.isnan(Rm)
    Vf = np.where(rv[None], V, 0.0)
    vmax = np.where(rv[None], V, -np.inf).max(axis=1, keepdims=True)
    vmin = np.where(rv[None], V, np.inf).min(axis=1, keepdims=True)
    ib, iw = np.where(types > 0, vmax, vmin), np.where(types > 0, vmin, vmax)
    with np.errstate(invalid="ignore"):
        db = np.sqrt(np.where(rv[None], (Vf - ib) ** 2, 0.0).sum(axis=2))
        dw = np.sqrt(np.where(rv[None], (Vf - iw) ** 2, 0.0).sum(axis=2))
        topsis = np.where(db + dw > 0, dw / np.where(db + dw > 0, db + dw, 1), 0.0)

    # PROMETHEE II (Tm handled natively, as in the scripts)
    flow = np.zeros((n, J))
    for j in range(J):
        x = m[:, j]
        if j == j_tm:
            gap = np.abs(tm - target)
            d = gap[None, :] - gap[:, None]
            pref = np.where(d <= q, 0.0, np.where(d >= p, 1.0, (d - q) / (p - q)))
        else:
            span = hi[j] - lo[j] if real[:, j].sum() > 1 else 1.0
            span = span if span > 0 else 1.0
            d = (x[:, None] - x[None, :]) * types[j]
            pref = np.where(d > 0, np.minimum(1.0, d / span), 0.0)
        pref = np.where(real[:, j][:, None] & real[:, j][None, :], pref, 0.0)
        np.fill_diagonal(pref, 0.0)
        flow[:, j] = pref.sum(axis=1) / max(n - 1, 1)
    promethee = W @ flow.T

    # VIKOR
    use = real & col & (best != worst)
    unit = np.where(use, (best - fill) / np.where((best - worst) != 0, best - worst, 1), 0.0)
    term = W[:, None, :] * unit[None]
    S = term.sum(axis=2)
    R = np.where(use[None], term, -np.inf).max(axis=2)
    none = ~use.any(axis=1)
    S[:, none], R[:, none] = np.nan, np.nan
    Sb, Sw = np.nanmin(S, axis=1, keepdims=True), np.nanmax(S, axis=1, keepdims=True)
    Rb, Rw = np.nanmin(R, axis=1, keepdims=True), np.nanmax(R, axis=1, keepdims=True)
    Q = 0.5 * (S - Sb) / np.where(Sw != Sb, Sw - Sb, 1) + 0.5 * (R - Rb) / np.where(Rw != Rb, Rw - Rb, 1)
    Q = np.where(np.isnan(Q), np.nanmax(np.where(np.isnan(Q), -np.inf, Q), axis=1, keepdims=True), Q)

    # GRA
    if fixed_gra:
        rng = np.where(hi > lo, hi - lo, 1)
        z = np.where(hi > lo, 1 - np.abs(fill - best) / rng, 1.0)
        xi = 0.5 / ((1 - z) + 0.5)
    else:
        diff = np.abs(fill - best)
        dmin, dmax = diff[real].min(), diff[real].max()
        dmax = dmax if dmax > 0 else 1.0
        xi = (dmin + 0.5 * dmax) / (diff + 0.5 * dmax)
    xi = np.where(real, xi, 0.0)
    cnt = real.sum(axis=1)
    gra = (W @ xi.T) / np.where(cnt > 0, cnt, 1)
    return {"topsis": topsis, "gra": gra, "promethee": promethee, "vikor": Q}


# ---------------------------------------------------------------- analyses
def regimes(ranking_variants=True):
    for state in c.STATES:
        rk = pd.read_csv(c.data_dir(state) / c.FILES[state]["rank"])
        for cid in sorted(rk.cluster_id.unique()):
            yield state, int(cid), "canonical"
            if state == "tamilnadu" and ranking_variants:
                yield state, int(cid), "no_margin_posthoc"


def top(names, rank_row, k):
    return [n for _, n in sorted(zip(rank_row, names), key=lambda t: t[0])][:k]


def tops(names, rank_row, k):
    return {n for n, r in zip(names, rank_row) if r <= k}


def reproduce():
    rows = []
    for state, cid, ranking in regimes():
        g = Regime(state, cid, ranking)
        names, r, tops_ = g.rank(g.file_weights())
        f = g.filed.reindex(names)
        cols = audit.run_v2.v1run.rank_cols(f)
        row = dict(state=state, cluster_id=cid, ranking=ranking, n=len(names))
        for m, col in cols.items():
            row[f"max_diff_{m}"] = float(np.abs(r[m][0] - f[col].values).max())
        row["same_top3"] = tops(names, r["consensus"][0], 3) == set(f.index[f.consensus_rank <= 3])
        row["max_diff_topsis_score"] = float(np.abs(tops_[0] - f.topsis_score.values).max())
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(g):
    """% real / imputed / missing per criterion over the regime's candidates."""
    props = PROP.drop_duplicates("product").set_index("product")
    names, raw, _, _ = g.matrix()
    source = {"Tm_fitness": ["Tm_melting"], "f_Tm": ["Tm_melting"], "latent_heat": ["latent_heat_melting"],
              "latent_heat_kJ_kg": ["latent_heat_melting"], "vol_latent_heat": ["latent_heat_melting", "density_solid"],
              "rho_H_MJ_m3": ["latent_heat_melting", "density_solid"], "thermal_conductivity": ["TC_solid"],
              "TC_W_mK": ["TC_solid"], "cycling": ["cycles_tested"], "cycles_confidence": ["cycles_tested"],
              "supercooling": ["Tm_freezing"], "thermal_margin": ["Tm_melting"]}
    rows = []
    for k in g.crit:
        counts = dict(real=0, imputed=0, missing=0, proxy=0)
        for n in names:
            v = g.pool.set_index("pcm_id").loc[n]
            if k == "cost":
                counts["missing"] += 1
            elif k == "corrosion":
                counts["proxy"] += 1
            elif n in props.index:
                p = props.loc[n]
                imp = any(bool(p.get(f"{s}_imputed", False)) for s in source[k])
                counts["imputed" if imp else "real"] += 1
            else:
                col = {"Tm_fitness": "Tm_C", "f_Tm": "Tm_C", "latent_heat": "latent_heat_kJ_kg",
                       "latent_heat_kJ_kg": "latent_heat_kJ_kg"}.get(k)
                val = v.get(col) if col else raw.loc[n, k]
                counts["real" if pd.notna(val) else "missing"] += 1
        rows.append(dict(state=g.state, cluster_id=g.cid, ranking=g.ranking, criterion=k, n=len(names),
                         **{f"pct_{a}": 100 * b / len(names) for a, b in counts.items()}))
    return rows


def analyse(g):
    rng = np.random.default_rng([SEED, c.STATES.index(g.state), g.cid])
    names, raw, _, m = g.matrix()
    base_names, base, score = g.rank(g.file_weights())
    base_top1, base_top3 = tops(names, base["consensus"][0], 1), tops(names, base["consensus"][0], 3)
    schemes, accept, reversal = [], [], []
    ok = g.has_data(raw)
    for gra_fixed in ([False] if g.uk else [False, True]):
        for name, w in g.schemes(raw, m).items():
            _, r, _ = g.rank(w, fixed_gra=gra_fixed)
            t1, t3 = tops(names, r["consensus"][0], 1), tops(names, r["consensus"][0], 3)
            schemes.append(dict(state=g.state, cluster_id=g.cid, ranking=g.ranking, scheme=name,
                                gra="normalised" if gra_fixed else "as_file", top1="; ".join(sorted(t1)),
                                top3="; ".join(top(names, r["consensus"][0], 3)),
                                top1_changed=t1 != base_top1, top3_changed=t3 != base_top3,
                                weights=";".join(f"{k}={v:.3f}" for k, v in zip(g.crit, w))))
        W = np.zeros((N_DRAWS, len(g.crit)))
        W[:, ok] = rng.dirichlet(np.ones(ok.sum()), N_DRAWS)
        _, r, _ = g.rank(W, fixed_gra=gra_fixed)
        ranks = r["consensus"]
        for i, n in enumerate(names):
            accept.append(dict(state=g.state, cluster_id=g.cid, ranking=g.ranking,
                               gra="normalised" if gra_fixed else "as_file", pcm=n,
                               nominal_rank=int(base["consensus"][0][i]), top1_share=(ranks[:, i] == 1).mean(),
                               top3_share=(ranks[:, i] <= 3).mean(), mean_rank=ranks[:, i].mean(),
                               **{f"rank{j}": (ranks[:, i] == j).mean() for j in range(1, len(names) + 1)}))

    # rank reversal at the nominal (file) weights
    w = g.file_weights()
    cases = [("removed", g.pool.loc[i, "pcm_id"], g.survivors.drop(i)) for i in g.survivors]
    cases += [("added_near_miss", g.pool.loc[i, "pcm_id"], g.survivors.append(pd.Index([i]))) for i in g.near]
    base_rank = dict(zip(names, base["consensus"][0]))
    for kind, who, rows in cases:
        if len(rows) < 2:
            continue
        nn, r, _ = g.rank(w, rows=rows)
        new = dict(zip(nn, r["consensus"][0]))
        common = [x for x in names if x in new]
        flips = sum((base_rank[a] - base_rank[b]) * (new[a] - new[b]) < 0
                    for i, a in enumerate(common) for b in common[i + 1:])
        best_old = {x for x in common if base_rank[x] == min(base_rank[y] for y in common)}
        best_new = {x for x in common if new[x] == min(new[y] for y in common)}
        reversal.append(dict(state=g.state, cluster_id=g.cid, ranking=g.ranking, change=kind, material=who,
                             pairs_reversed=flips, leader_among_originals_changed=best_old != best_new,
                             new_material_rank=new.get(who) if kind == "added_near_miss" else np.nan))
    return schemes, accept, reversal


def main():
    rep = reproduce()
    rep.to_csv(c.OUT / "mcdm_reproduction.csv", index=False)
    if not rep.same_top3.all():
        print(rep.to_string(index=False))
        raise SystemExit("GATE FAILED: v3 code does not reproduce a filed Top-3")
    schemes, accept, reversal, cov = [], [], [], []
    for state, cid, ranking in regimes():
        g = Regime(state, cid, ranking)
        a, b, r = analyse(g)
        schemes += a
        accept += b
        reversal += r
        cov += coverage(g)
    pd.DataFrame(schemes).to_csv(c.OUT / "weights_schemes.csv", index=False)
    pd.DataFrame(accept).to_csv(c.OUT / "weights_rank_acceptability.csv", index=False)
    pd.DataFrame(reversal).to_csv(c.OUT / "rank_reversal.csv", index=False)
    pd.DataFrame(cov).to_csv(c.OUT / "criteria_coverage.csv", index=False)
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
