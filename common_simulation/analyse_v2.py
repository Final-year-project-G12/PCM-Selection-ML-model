"""Preregistered statistics and outcome statements (PREREGISTRATION.md sections 6 to 8).

Reads outputs_v2/{summary.csv, runs_main.csv.gz, candidates.csv}; writes regime_results.csv,
state_statements.csv, sweep.csv, delivery_fraction.csv and RESULTS.md in outputs_v2/.
"""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

OUT = Path(__file__).resolve().parent / "outputs_v2"
SEED = 20261223
FLOOR = 5.0
NOT_SENSITIVITY = {"main", "added", "sweep", "frac05", "frac10", "frac20", "frac30", "frac50"}
METHODS = ["consensus", "topsis", "gra", "promethee", "vikor", "tm_only", "latent_only"]


def pearson_rows(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    den = np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    return np.where(den > 0, (x * y).sum(-1) / np.where(den > 0, den, 1), np.nan)


def perm_p(score, value, rho, rng):
    """Two-sided permutation p for Spearman rho: exact for n <= 9, else 100,000 draws."""
    n = len(score)
    rs, rv = rankdata(score), rankdata(value)
    if n <= 9:
        P = np.array(list(permutations(range(n))))
    else:
        P = np.argsort(rng.random((100_000, n)), axis=1)
    r = pearson_rows(rs[P], np.broadcast_to(rv, P.shape))
    hits = (np.abs(r) >= abs(rho) - 1e-12).sum()
    return hits / len(P) if n <= 9 else (hits + 1) / (len(P) + 1)


def tau_rows(score, value):
    """Kendall tau-b of one score vector against many value rows."""
    i, j = np.triu_indices(len(score), 1)
    a = np.sign(score[i] - score[j])
    b = np.sign(value[:, i] - value[:, j])
    den = np.sqrt((a != 0).sum() * (b != 0).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), np.nan)


def top3_sets(score):
    return np.argsort(-score, kind="stable")[:3]


def regime_stats(cand, aux, delta, grid, target, rng):
    """cand: one regime's rows; aux: mean E_aux aligned to cand; grid: [pcm, point, year]."""
    n = len(cand)
    npt, ny = grid.shape[1], grid.shape[2]
    B = 10_000
    wp = np.stack([np.bincount(r, minlength=npt) for r in rng.integers(0, npt, (B, npt))]) / npt
    wy = np.stack([np.bincount(r, minlength=ny) for r in rng.integers(0, ny, (B, ny))]) / ny
    boot = np.einsum("ipy,bp,by->bi", grid, wp, wy, optimize=True)
    boot_rank = rankdata(-boot, axis=1)
    third = np.sort(aux)[min(2, n - 1)]
    out = []
    for m in METHODS:
        if m == "tm_only":
            score = -(cand["Tm"] - target).abs().values
        elif m == "latent_only":
            score = cand["L"].values.astype(float)
        else:
            col = f"rank_{m}"
            if col not in cand or cand[col].isna().any():
                continue
            score = -cand[col].values.astype(float)
        row = dict(method=m, n=n)
        top = np.flatnonzero(score == score.max())
        row["top1"] = "; ".join(cand["pcm"].values[top])
        row["regret_kWh"] = aux[top].mean() - aux.min()
        rb = boot[:, top].mean(1) - boot.min(1)
        row["regret_lo"], row["regret_hi"] = np.percentile(rb, [2.5, 97.5])
        if np.ptp(score) > 0 and np.ptp(aux) > 0:
            rho = pearson_rows(rankdata(score), rankdata(-aux))
            row["rho"] = float(rho)
            row["tau"] = kendalltau(score, -aux).statistic
            row["p_rho"] = perm_p(score, -aux, float(rho), rng) if n > 4 else np.nan
            rb = pearson_rows(np.broadcast_to(rankdata(score), boot.shape), boot_rank)
            row["rho_lo"], row["rho_hi"] = np.nanpercentile(rb, [2.5, 97.5])
            tb = tau_rows(score, -boot)
            row["tau_lo"], row["tau_hi"] = np.nanpercentile(tb, [2.5, 97.5])
        row["top3_overlap"] = f"{int((aux[top3_sets(score)] <= third + delta).sum())}/{min(3, n)}"
        out.append(row)
    # random order: expected values over 10,000 draws
    pick = np.argsort(rng.random((10_000, n)), axis=1)[:, :3]
    out.append(dict(method="random", n=n, regret_kWh=aux.mean() - aux.min(),
                    top3_overlap=f"{(aux[pick] <= third + delta).sum(1).mean():.2f}/{min(3, n)}"))
    return out


def main():
    summ = pd.read_csv(OUT / "summary.csv")
    runs = pd.read_csv(OUT / "runs_main.csv.gz")
    cands = pd.read_csv(OUT / "candidates.csv")
    from run_v2 import targets
    tgt = {s: targets(s) for s in cands.state.unique()}
    rng = np.random.default_rng(SEED)

    rows, sweep_rows = [], []
    for (state, cid, design), g in summ[summ.design.isin(["a", "b", "c1", "c2"])].groupby(
            ["state", "cluster_id", "design"]):
        cc = cands[(cands.state == state) & (cands.cluster_id == cid)]
        order = cc[cc.ranking == "canonical"]["pcm"].tolist()
        piv = g[g.pcm.isin(order)].pivot_table(index="pcm", columns="variant", values="aux_kWh").loc[order]
        aux = piv["main"].values
        i, j = np.triu_indices(len(order), 1)
        sens = [v for v in piv.columns if v not in NOT_SENSITIVITY and piv[v].notna().all()]
        diffs = []
        for v in sens:
            shift = piv[v].values - aux
            diffs.append(np.abs(shift[i] - shift[j]))
        diffs = np.array(diffs)
        u = float(np.percentile(diffs, 95))
        delta = max(u, FLOOR)
        worst_variant = sens[int(np.argmax(np.percentile(diffs, 95, axis=1)))]

        water = g[g.pcm == "__water__"].set_index("variant")["aux_kWh"]
        gain = water["main"] - aux.min()
        added_gain = water["added"] - piv["added"].min()

        sw = g[g.variant == "sweep"].copy()
        sw["Tm"] = sw.pcm.str[2:].astype(int)
        sw = sw.sort_values("Tm")
        near = sw.Tm[sw.aux_kWh <= sw.aux_kWh.min() + delta]
        target = float(tgt[state][cid])
        best_tm = int(sw.Tm.iloc[int(np.argmin(sw.aux_kWh.values))])
        sweep_rows.append(dict(state=state, cluster_id=cid, design=design, best_Tm_C=best_tm,
                               near_best_lo=near.min(), near_best_hi=near.max(), near_best_n=len(near),
                               Tm_target_C=target,
                               target_inside=bool(int(round(target)) in set(near)),
                               sweep_spread_kWh=sw.aux_kWh.max() - sw.aux_kWh.min(), delta_kWh=delta))

        r = runs[(runs.state == state) & (runs.cluster_id == cid) & (runs.design == design)
                 & runs.pcm.isin(order)]
        cube = r.set_index(["pcm", "point", "year"])["aux_kWh"].unstack(["point", "year"]).loc[order]
        pts = list(dict.fromkeys(c[0] for c in cube.columns))
        yrs = sorted(set(c[1] for c in cube.columns))
        grid = np.stack([np.stack([cube[(p, y)].values for y in yrs], 1) for p in pts], 1)

        for ranking, cr in cc.groupby("ranking"):
            cr = cr.set_index("pcm").loc[order].reset_index()
            stats = regime_stats(cr, aux, delta, grid, target, rng)
            tm_regret = next(s["regret_kWh"] for s in stats if s["method"] == "tm_only")
            spread = aux.max() - aux.min()
            demand = g[(g.variant == "main") & (g.pcm == "__water__")].demand_kWh.iloc[0]
            for s in stats:
                if spread <= delta:
                    outcome = "choice does not matter"
                elif s["regret_kWh"] <= delta:
                    outcome = "matters; Top-1 as good as best"
                else:
                    outcome = "matters; Top-1 loses energy"
                rows.append(dict(state=state, cluster_id=cid, design=design, ranking=ranking, **s,
                                 spread_kWh=spread, delta_kWh=delta, u_kWh=u, largest_u_from=worst_variant,
                                 demand_kWh=demand, water_aux_kWh=water["main"], best_aux_kWh=aux.min(),
                                 best_pcm=order[int(np.argmin(aux))], pcm_gain_kWh=gain,
                                 pcm_gain_added_volume_kWh=added_gain, outcome=outcome,
                                 adds_value_over_tm_only=bool(s["regret_kWh"] <= tm_regret - delta),
                                 pcm_beats_water=bool(gain > delta),
                                 note="too small to interpret" if len(order) <= 4 else ""))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "regime_results.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(OUT / "sweep.csv", index=False)

    st = []
    con = res[res.method == "consensus"]
    for (state, design, ranking), g in con.groupby(["state", "design", "ranking"]):
        half = len(g) / 2.0

        def majority(series):
            vc = series.value_counts()
            return vc.index[0] if vc.iloc[0] > half else "mixed"

        st.append(dict(state=state, design=design, ranking=ranking, regimes=len(g),
                       statement=majority(g.outcome),
                       adds_value_over_tm_only=majority(g.adds_value_over_tm_only.map(
                           {True: "yes", False: "no added value shown"})),
                       pcm_benefit=majority(g.pcm_beats_water.map(
                           {True: "beats equal-volume water", False: "no demonstrated PCM benefit"}))))
    pd.DataFrame(st).to_csv(OUT / "state_statements.csv", index=False)

    # delivery temperature and PCM fraction sensitivities
    keep = summ[summ.design.str.startswith("a_T") | summ.variant.str.startswith("frac")
                | ((summ.variant == "main") & summ.design.isin(["a", "b", "c1", "c2"]))]
    out = []
    for (state, cid, design, variant), g in keep.groupby(["state", "cluster_id", "design", "variant"]):
        w = summ[(summ.state == state) & (summ.cluster_id == cid) & (summ.design == design)
                 & (summ.variant == "main") & (summ.pcm == "__water__")].aux_kWh.iloc[0]
        p = g[g.pcm != "__water__"]
        cc = cands[(cands.state == state) & (cands.cluster_id == cid) & (cands.ranking == "canonical")]
        top = cc.pcm[cc.rank_consensus == cc.rank_consensus.min()]
        out.append(dict(state=state, cluster_id=cid, design=design, variant=variant, water_aux_kWh=w,
                        best_aux_kWh=p.aux_kWh.min(), best_pcm=p.pcm.iloc[int(np.argmin(p.aux_kWh.values))],
                        spread_kWh=p.aux_kWh.max() - p.aux_kWh.min(),
                        top1_regret_kWh=p[p.pcm.isin(top)].aux_kWh.mean() - p.aux_kWh.min(),
                        gain_over_water_kWh=w - p.aux_kWh.min()))
    pd.DataFrame(out).to_csv(OUT / "delivery_fraction.csv", index=False)
    write_report(res, pd.DataFrame(sweep_rows), pd.DataFrame(st))


def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
    return head + "\n" + body


def write_report(res, sweep, st):
    tests = pd.read_csv(OUT / "tests.csv")
    lines = ["# v2 results", "", "Generated by `common_simulation/run_v2.py`. Plan: `../PREREGISTRATION.md`.",
             "All energies are kWh/yr of auxiliary heat. Positive rho/tau means the ranking agrees with the",
             "simulation. The simulator is **not validated** against an experiment.", "", "## Tests", "",
             table(tests.assign(value=tests.value.map(lambda v: f"{v:.3g}"))), "", "## State statements", "",
             table(st)]
    for design in ["a", "b", "c1", "c2"]:
        g = res[(res.design == design) & (res.method == "consensus")]
        t = pd.DataFrame({
            "state": g.state, "regime": g.cluster_id, "ranking": g.ranking, "n": g.n,
            "rho [95 %]": [f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(g.rho, g.rho_lo, g.rho_hi)],
            "tau [95 %]": [f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(g.tau, g.tau_lo, g.tau_hi)],
            "p": ["n/m" if np.isnan(p) else f"{p:.3f}" for p in g.p_rho], "Top-3": g.top3_overlap,
            "regret [95 %]": [f"{a:.1f} [{b:.1f}, {c:.1f}]" for a, b, c in
                              zip(g.regret_kWh, g.regret_lo, g.regret_hi)],
            "spread": g.spread_kWh.round(1), "delta": g.delta_kWh.round(1),
            "gain over water": g.pcm_gain_kWh.round(1), "outcome": g.outcome, "note": g.note.fillna("")})
        lines += ["", f"## Design {design}: MCDM consensus against simulation", "", table(t)]
    g = res[res.ranking == "canonical"].groupby(["state", "design", "method"])[["rho", "regret_kWh"]].mean()
    lines += ["", "## Methods and baselines (mean over regimes, canonical ranking)", "",
              table(g.round(2).reset_index().fillna(""))]
    lines += ["", "## Melting-point sweep (synthetic PCM)", "", table(sweep.round(1))]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", OUT / "RESULTS.md")


if __name__ == "__main__":
    main()
