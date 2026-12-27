"""PREREGISTRATION_v3 section 4 (number of clusters) and D1 (pooled comparison)."""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture

import v3_common as c

warnings.filterwarnings("ignore")
KS = range(2, 13)
N_BOOT = 500
SEED = 42
CURRENT_K = {"rajasthan": 3, "tamilnadu": 3, "uttarakhand": 4, "assam": 4}
GROUPS = {
    "temperature": ("T_sunrise", "T_sunset", "diurnal", "DTR"),
    "irradiance": ("GHI_noon", "GHI_sunset", "GHI_daily", "GHI_mean", "SAI"),
    "cloudiness": ("kt_", "cloudy", "CCI", "monsoon"),
    "humidity": ("RH_", "HSI"),
    "wind": ("wind_",),
    "daylength": ("daylength",),
    "pcm_requirement": ("Tm_target", "L_required"),
    "interactions": ("int_",),
    "principal_components": ("PC",),
    "seasonality": ("seasonality",),
}


def gmm(k, cov="diag", seed=SEED, n_init=10):
    return GaussianMixture(n_components=k, covariance_type=cov, random_state=seed, n_init=n_init)


def matrix(state):
    sig = c.signature(state)
    z = [x for x in sig.columns if x.endswith("_z")]
    X = sig[z].fillna(sig[z].median()).values
    lab = c.assignments(state).set_index("point_id").cluster_id.reindex(sig.point_id).values
    pos = c.population_points(state).set_index("point_id").reindex(sig.point_id)
    block = (np.floor(pos.lat.values).astype(int) * 1000 + np.floor(pos.lon.values).astype(int))
    return sig.point_id.values, X, [x[:-2] for x in z], lab, block


def jaccards(base, pred):
    out = []
    for k in np.unique(base):
        a = base == k
        out.append(max((a & (pred == j)).sum() / (a | (pred == j)).sum() for j in np.unique(pred)))
    return out


def one_resample(X, k, base, idx, seed):
    try:
        pred = gmm(k, seed=seed, n_init=1).fit(X[idx]).predict(X)
    except ValueError:
        return None
    return adjusted_rand_score(base, pred), jaccards(base, pred)


def resample_stability(X, k, base, block, spatial):
    rng = np.random.default_rng([SEED, k, int(spatial)])
    n = len(X)
    ids = np.unique(block)
    members = {b: np.where(block == b)[0] for b in ids}
    idxs = []
    for _ in range(N_BOOT):
        if spatial:
            idx = np.concatenate([members[b] for b in rng.choice(ids, len(ids))])
        else:
            idx = rng.integers(0, n, n)
        idxs.append(idx)
    res = Parallel(n_jobs=-1)(delayed(one_resample)(X, k, base, i, SEED + j) for j, i in enumerate(idxs))
    res = [r for r in res if r is not None and len(r[1])]
    return (float(np.mean([r[0] for r in res])), np.mean([r[1] for r in res], axis=0), len(res),
            len(ids))


def table(state, X, block):
    rows, fits = [], {}
    for k in KS:
        m = gmm(k).fit(X)
        lab, post = m.predict(X), m.predict_proba(X)
        ent = -np.sum(post * np.log(np.clip(post, 1e-300, 1)))
        ari_p, jac_p, n_p, _ = resample_stability(X, k, lab, block, False)
        ari_s, jac_s, n_s, n_blocks = resample_stability(X, k, lab, block, True)
        nun = len(np.unique(lab))
        rows.append(dict(state=state, k=k, BIC=m.bic(X), AIC=m.aic(X), ICL=m.bic(X) + 2 * ent,
                         silhouette=silhouette_score(X, lab) if nun > 1 else np.nan,
                         davies_bouldin=davies_bouldin_score(X, lab) if nun > 1 else np.nan,
                         calinski_harabasz=calinski_harabasz_score(X, lab) if nun > 1 else np.nan,
                         bootstrap_ari=ari_p, spatial_block_ari=ari_s, n_blocks=n_blocks,
                         resamples_ok=min(n_p, n_s), smallest_cluster=int(np.bincount(lab, minlength=k).min())))
        fits[k] = (lab, post, jac_p, jac_s)
    return pd.DataFrame(rows), fits


def rule(t):
    ok = t[t.smallest_cluster >= 3]
    best = ok.spatial_block_ari.max()
    return int(ok[ok.spatial_block_ari >= best - 0.05].k.min())


def ablate(state, X, feats, k):
    base = gmm(k).fit_predict(X)
    rows = []

    def add(kind, what, Xs, cov="diag", seed=SEED):
        try:
            a = adjusted_rand_score(base, gmm(k, cov, seed).fit_predict(Xs))
        except ValueError:
            a = np.nan
        rows.append(dict(state=state, k=k, kind=kind, removed_or_setting=what,
                         n_features=Xs.shape[1], ari_vs_base=a))

    for i, f in enumerate(feats):
        add("drop_feature", f, np.delete(X, i, axis=1))
    for g, pre in GROUPS.items():
        idx = [i for i, f in enumerate(feats) if f.startswith(pre)]
        if idx:
            add("drop_group", g, np.delete(X, idx, axis=1))
    for cov in ("diag", "tied", "spherical", "full"):
        add("covariance", cov, X, cov=cov)
    for s in range(20):
        add("seed", str(s), X, seed=s)
    return rows


def main():
    tables, ablations, members, regimes, chosen = [], [], [], [], []
    pooled = []
    for state in c.STATES:
        ids, X, feats, cur, block = matrix(state)
        t, fits = table(state, X, block)
        k_rule, k_cur = rule(t), CURRENT_K[state]
        tables.append(t)
        lab, post, jac_p, jac_s = fits[k_cur]
        ari_file = adjusted_rand_score(cur, lab)
        const = [f for i, f in enumerate(feats) if np.ptp(X[:, i]) == 0]
        chosen.append(dict(state=state, n_points=len(X), n_features=len(feats), current_k=k_cur,
                           rule_k=k_rule, ari_refit_vs_saved_labels=ari_file,
                           bic_min_k=int(t.loc[t.BIC.idxmin(), "k"]), aic_min_k=int(t.loc[t.AIC.idxmin(), "k"]),
                           icl_min_k=int(t.loc[t.ICL.idxmin(), "k"]), constant_features=";".join(const)))
        pmax = post.max(axis=1)
        members += [dict(state=state, point_id=i, saved_cluster=int(s), refit_cluster=int(r),
                         max_probability=p) for i, s, r, p in zip(ids, cur, lab, pmax)]
        for j, k in enumerate(np.unique(lab)):
            m = lab == k
            overlap = pd.Series(cur[m]).mode().iloc[0]
            regimes.append(dict(state=state, refit_cluster=int(k), matching_saved_cluster=int(overlap),
                                n_points=int(m.sum()), share_points=m.mean(),
                                points_below_0p8=int((pmax[m] < 0.8).sum()),
                                jaccard_bootstrap=jac_p[j], jaccard_spatial_block=jac_s[j],
                                flag_small=bool(m.sum() < 5 or m.mean() < 0.05),
                                flag_unstable=bool(jac_p[j] < 0.6)))
        for k in sorted({k_cur, k_rule}):
            ablations += ablate(state, X, feats, k)
        pooled.append(c.signature(state).assign(state=state, saved=cur))
        print(state, "rule K =", k_rule, "current K =", k_cur, flush=True)
    pd.concat(tables).to_csv(c.OUT / "cluster_number_metrics.csv", index=False)
    pd.DataFrame(chosen).to_csv(c.OUT / "cluster_number_decision.csv", index=False)
    pd.DataFrame(members).to_csv(c.OUT / "cluster_membership.csv", index=False)
    pd.DataFrame(regimes).to_csv(c.OUT / "cluster_regime_flags.csv", index=False)
    pd.DataFrame(ablations).to_csv(c.OUT / "cluster_ablation.csv", index=False)

    # D1: one pooled clustering, comparison only. Raw common features, standardised on the pool.
    pool = pd.concat(pooled, ignore_index=True, join="inner")
    raw = [x for x in pool.columns if f"{x}_z" in pool.columns and not x.startswith("PC")]
    Z = pool[raw].fillna(pool[raw].median())
    sd = Z.std(ddof=0).replace(0, 1)
    Z = ((Z - Z.mean()) / sd).values
    state_regime = pool.state + pool.saved.astype(str)
    rows = []
    for k in KS:
        m = gmm(k).fit(Z)
        lab = m.predict(Z)
        rows.append(dict(k=k, n_features=len(raw), BIC=m.bic(Z), silhouette=silhouette_score(Z, lab),
                         ari_vs_states=adjusted_rand_score(pool.state, lab),
                         ari_vs_14_regimes=adjusted_rand_score(state_regime, lab),
                         clusters_spanning_states=int(sum(pool.state[lab == j].nunique() > 1
                                                          for j in np.unique(lab)))))
    pd.DataFrame(rows).to_csv(c.OUT / "pooled_clustering.csv", index=False)
    print(pd.DataFrame(chosen).to_string(index=False))


if __name__ == "__main__":
    main()
