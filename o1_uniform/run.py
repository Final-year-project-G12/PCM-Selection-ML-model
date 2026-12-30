"""One Objective 1 pipeline for all four states: design basis -> feasibility -> ranking -> Monte Carlo.

Ranking functions are the existing ones in era5-assam/08_mcdm_ranking.py (the Rajasthan/TN versions plus
min-max normalisation before GRA). Writes only to o1_uniform/outputs/<state>/d<delivery>/.

    python run.py <state> <delivery_C>     one state at one delivery temperature
    python run.py <state> <delivery_C> <K>  mains = air temperature + K (writes d<delivery>_mains<K>/)
    python run.py --check                  shared code reproduces the saved Assam Top-3
"""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import o1_config as cfg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = {
    "rajasthan": ("climate_signature_rajasthan.csv", "cluster_assignments_rajasthan_levelA.csv"),
    "tamilnadu": ("signatures/climate_signature_tamilnadu.csv", "clustering/cluster_assignments_tamilnadu.csv"),
    "uttarakhand": (None, None),
    "assam": ("climate_signature_assam.csv", "cluster_assignments_assam_levelA.csv"),
}
KOPPEN = ROOT / "era5-rajasthan" / "data" / "raw" / "koppen"


def load_library():
    sys.path.insert(0, str(ROOT / "era5-assam"))
    spec = importlib.util.spec_from_file_location("mcdm", ROOT / "era5-assam" / "08_mcdm_ranking.py")
    m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
    return m


def use_common_criteria(m):
    """Seven criteria: cost (no data column) and thermal margin dropped; priors renormalised."""
    m.USE_THERMAL_MARGIN = False
    m.CRITERIA = list(cfg.COMMON["criteria"])
    w = {"Tm_fitness": 0.24, "latent_heat": 0.20, "vol_latent_heat": 0.12, "thermal_conductivity": 0.13,
         "cycling": 0.11, "supercooling": 0.08, "corrosion": 0.06}
    m.LITERATURE_WEIGHTS_TABLE13 = {k: v / sum(w.values()) for k, v in w.items()}
    m.NEAR_ZERO_IDEAL_COST_CRITERIA = ["supercooling", "corrosion"]
    m.N_DRAWS = cfg.COMMON["mc_draws"]
    base = m.build_criteria_matrix
    m.build_criteria_matrix = lambda *a, **k: base(*a, **k).drop(columns="cost")


# ---------------------------------------------------------------- climate and design basis
def points(state):
    """One row per grid point: climate values plus regime label."""
    if state == "uttarakhand":
        d = HERE / "outputs" / state / "regimes"
        sig = pd.read_csv(d / "work" / "signatures" / "climate_signature_uttarakhand.csv")
        lab = pd.read_csv(d / "cluster_assignments.csv")
    else:
        d = ROOT / f"era5-{state}" / "data" / "processed"
        sig, lab = (pd.read_csv(d / f) for f in FILES[state])
    sig = sig.rename(columns={sig.columns[0]: "point_id"})
    pos = pd.read_csv(ROOT / f"era5-{state}" / "data" / "processed" / "population_grid_points.csv")
    cols = ["point_id", "Ta_mean", "kt_daily_mean", "kt_worst_month", "HSI_sunrise"]
    out = sig[cols].merge(lab[["point_id", "cluster_id"]], on="point_id")
    return out.merge(pos[["point_id", "lat", "lon", "population"]], on="point_id")


def design_basis(p, s):
    target = s["delivery_C"] + s["approach_K"]
    ratio = (p.kt_worst_month / p.kt_daily_mean).clip(upper=1.0)
    p = p.assign(Tm_target_C=target,
                 Tm_target_capped_C=np.minimum(target, p.Ta_mean + ratio * (target - p.Ta_mean)),
                 T_mains_C=p.Ta_mean + s["mains_offset_K"])
    q = s["daily_draw_L"] * s["cp_water"] * (s["delivery_C"] - p.T_mains_C)
    p["L_required_kJ_per_kg"] = s["pcm_share"] * q / s["pcm_mass_kg"]
    cols = ["Ta_mean", "HSI_sunrise", "Tm_target_C", "Tm_target_capped_C", "T_mains_C", "L_required_kJ_per_kg"]
    rows = []
    for cid, g in p.groupby("cluster_id"):
        w = g.population if g.population.sum() > 0 else None
        rows.append(dict(cluster_id=int(cid), n_points=len(g),
                         **{c: float(np.average(g[c], weights=w)) for c in cols}))
    return pd.DataFrame(rows)


def koppen_check(state, p):
    """Report only. Beck et al. 2018 present-day 1 km classes against the regime labels."""
    import rasterio
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    with rasterio.open(KOPPEN / "Beck_KG_V1_present_0p0083.tif") as src:
        codes = [int(v[0]) for v in src.sample(zip(p.lon, p.lat))]
    return dict(state=state, n_points=len(p), n_regimes=p.cluster_id.nunique(), n_classes=len(set(codes)),
                largest_class_share=pd.Series(codes).value_counts(normalize=True).iloc[0],
                ari=adjusted_rand_score(codes, p.cluster_id), nmi=normalized_mutual_info_score(codes, p.cluster_id))


# ---------------------------------------------------------------- database and filter
def database(m):
    """55 manufacturer rows + 3 non-duplicate literature rows."""
    spec = importlib.util.spec_from_file_location("filt", ROOT / "era5-assam" / "07_feasibility_filter.py")
    f = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(f)
    csv = ROOT / "PCM_data" / "data" / "PCM_Properties_cleaned_mice_pmm_detailed.csv"
    lit = f.literature_rows()
    a = pd.concat([f.load_manufacturer_rows(csv), lit[lit.pcm_id.isin(cfg.LITERATURE_KEEP)]], ignore_index=True)
    m.PCM_MANUFACTURER_CSV = csv
    lr = m.literature_rich_properties()
    rich = pd.concat([m.load_rich_pcm_properties(), lr[lr.pcm_id.isin(cfg.LITERATURE_KEEP)]], ignore_index=True)
    assert len(a) == len(rich) == 58, (len(a), len(rich))
    return a, rich


def feasible(db, prof, s):
    """Window + absolute band + charging cap, then the latent-heat floor with a stepped-down kappa."""
    cap, need = prof.Tm_target_capped_C, prof.L_required_kJ_per_kg
    base = db.Tm_C.between(*s["band_C"]) & (db.Tm_C <= cap)
    for r in range(s["max_relax"] + 1):
        widen = r * s["relax_step_K"]
        pool = db[base & db.Tm_C.between(cap + s["window_low"] - widen, cap + s["window_high"] + widen)]
        strict = pool[pool.latent_heat_kJ_kg >= max(s["latent_floor_kJ_kg"], s["kappa_start"] * need)]
        if len(strict) >= s["min_after_window"]:
            break
    kappa = s["kappa_start"]
    while True:
        out = pool[pool.latent_heat_kJ_kg >= max(s["latent_floor_kJ_kg"], kappa * need)]
        if len(out) >= s["min_survivors"] or kappa <= 0:
            break
        kappa = round(kappa - s["kappa_step"], 2)
    return out.reset_index(drop=True), dict(window_widen_K=widen, n_in_window=len(pool), kappa=kappa,
                                             latent_floor_used=max(s["latent_floor_kJ_kg"], kappa * need),
                                             n_survivors=len(out))


# ---------------------------------------------------------------- ranking
def rank(m, cand, prof, hsi_min, hsi_max):
    tm, need = prof.Tm_target_capped_C, prof.L_required_kJ_per_kg
    matrix = m.build_criteria_matrix(cand, tm, need)
    prior = m.reweight_corrosion_for_cluster(m.LITERATURE_WEIGHTS_TABLE13, prof.HSI_sunrise, hsi_min, hsi_max)
    weights = m.blended_weights(m.entropy_weights(matrix), prior)
    borda, ranks, _ = m.run_pipeline_once(cand, weights, tm, need, matrix)
    mc = m.monte_carlo(cand, weights, tm, need, m.N_DRAWS, np.random.default_rng(m.RANDOM_STATE))
    out = cand.set_index("pcm_id")[["Tm_C", "latent_heat_kJ_kg", "supercooling_K", "source"]].copy()
    for name, r in ranks.items():
        out[f"{name}_rank"] = r.astype(int)
    out["borda_score"] = borda
    out["consensus_rank"] = borda.rank(ascending=False, method="min").astype(int)
    out["copeland_score"] = m.copeland(ranks)
    out["kendalls_w"] = m.kendalls_w(ranks)
    out["mc_top3_pct"] = pd.Series(mc["top3_pct"])
    out["mc_top1_pct"] = pd.Series(mc["top1_pct"])
    for k, v in weights.items():
        out[f"weight_{k}"] = v
    return out.sort_values(["consensus_rank", "mc_top3_pct"], ascending=[True, False]).reset_index()


def run(state, delivery, mains=None):
    m = load_library()
    use_common_criteria(m)
    s = cfg.settings(state)
    s["delivery_C"] = delivery
    if mains is not None:
        s["mains_offset_K"] = mains
    db, rich = database(m)
    p = points(state)
    prof = design_basis(p, s)
    tag = "" if mains is None else f"_mains{mains:+.0f}"
    out = HERE / "outputs" / state / f"d{delivery:.0f}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    all_rows, pool_rows = [], []
    for pr in prof.itertuples():
        pool, info = feasible(db, pr, s)
        pool_rows.append(dict(cluster_id=pr.cluster_id, **info))
        if pool.empty:
            continue
        cand = pool.merge(rich, on=["pcm_id", "family"], how="left")
        if len(cand) == 1:
            r = cand[["pcm_id", "Tm_C", "latent_heat_kJ_kg"]].assign(consensus_rank=1)
        else:
            r = rank(m, cand, pr, prof.HSI_sunrise.min(), prof.HSI_sunrise.max())
        all_rows.append(r.assign(cluster_id=pr.cluster_id))
        print(state, delivery, "regime", pr.cluster_id, info["n_survivors"], "candidates, kappa", info["kappa"],
              "Top3:", ", ".join(r.pcm_id.head(3)), flush=True)
    prof.merge(pd.DataFrame(pool_rows), on="cluster_id").to_csv(out / "design_basis_and_pool.csv", index=False)
    full = pd.concat(all_rows, ignore_index=True)
    full.to_csv(out / "rankings_full.csv", index=False)
    full[full.consensus_rank <= 3].to_csv(out / "top3.csv", index=False)
    if mains is None:
        pd.DataFrame([koppen_check(state, p)]).to_csv(HERE / "outputs" / state / "koppen.csv", index=False)


def check():
    """The imported ranking code, with the old criteria and old pools, must give the saved Assam Top-3."""
    m = load_library()
    d = ROOT / "era5-assam" / "data" / "processed"
    surv = pd.read_csv(d / "feasibility_survivors_by_cluster_kappa_calibrated.csv")
    surv = surv[surv.survives_all]
    profiles = pd.read_csv(d / "cluster_profiles_assam.csv")
    rich = pd.concat([m.load_rich_pcm_properties(), m.literature_rich_properties()], ignore_index=True)
    surv = surv.merge(rich, on=["pcm_id", "family"], how="left", suffixes=("", "_rich"))
    saved = pd.read_csv(ROOT / "era5-assam" / "data" / "processed" / "mcdm_full_rankings.csv")
    m.N_DRAWS = 1
    for pr in profiles.itertuples():
        cand = surv[surv.cluster_id == pr.cluster_id].reset_index(drop=True)
        r = rank(m, cand, pr, profiles.HSI_sunrise.min(), profiles.HSI_sunrise.max())
        old = saved[saved.cluster_id == pr.cluster_id].set_index("pcm_id").consensus_rank
        same = (r.set_index("pcm_id").consensus_rank == old.reindex(r.pcm_id)).mean()
        print("regime", pr.cluster_id, "n", len(r), "share of ranks identical to saved:", round(float(same), 3))


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check()
    else:
        run(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else None)
