"""Re-run the O1 simulation cross-check for all four states with ONE model.

Reads each state's existing O1 outputs (read-only) and writes new files to
common_simulation/outputs/ . Nothing in the state folders is modified.

Run with the project venv:  ..\\.venv\\Scripts\\python.exe common_simulation\\run_common_validation.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import sim_common as sc  # noqa: E402

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
MANUF = ROOT / "PCM_data" / "data" / "PCM_Properties_cleaned_mice_pmm_detailed.csv"

FILES = {
    "rajasthan": dict(d="era5-rajasthan/data/processed/", rank="mcdm_full_rankings.csv",
                      assign="cluster_assignments_rajasthan_levelA.csv",
                      sig="climate_signature_rajasthan.csv", prof="cluster_profiles_rajasthan.csv"),
    "tamilnadu": dict(d="era5-tamilnadu/data/processed/", rank="pcm/mcdm_full_rankings.csv",
                      assign="clustering/cluster_assignments_tamilnadu.csv",
                      sig="signatures/climate_signature_tamilnadu.csv",
                      prof="clustering/cluster_profiles_tamilnadu.csv"),
    "uttarakhand": dict(d="era5-uttarakhand/data/processed/", rank="pcm/mcdm_full_scores_by_cluster.csv",
                        assign="clustering/cluster_assignments_uttarakhand.csv",
                        sig="signatures/climate_signature_uttarakhand.csv", prof=None),
    "assam": dict(d="era5-assam/data/processed/", rank="mcdm_full_rankings.csv",
                  assign="cluster_assignments_assam_levelA.csv",
                  sig="climate_signature_assam.csv", prof="cluster_profiles_assam.csv"),
}


def medoid(cid, assign, sig, zc):
    pts = assign.loc[assign["cluster_id"] == cid, "point_id"].tolist()
    sub = sig[sig["point_id"].isin(pts)].set_index("point_id")
    X = sub[zc].fillna(sub[zc].median()).values
    return sub.index[int(np.argmin(np.sqrt(((X - X.mean(axis=0)) ** 2).sum(axis=1))))]


def pcm_props():
    m = pd.read_csv(MANUF)
    out = m[["product", "density_solid", "Cp_solid", "Cp_liquid", "TC_solid"]].rename(columns={
        "product": "pcm_key", "density_solid": "density_solid_kg_m3", "TC_solid": "TC_solid_WmK"})
    out["Cp_solid_JkgK"] = out["Cp_solid"] * 1000.0
    out["Cp_liquid_JkgK"] = out["Cp_liquid"] * 1000.0
    return out.drop(columns=["Cp_solid", "Cp_liquid"]).drop_duplicates("pcm_key")


def rank_cols(df):
    cols = {}
    for key in ("topsis", "gra", "promethee", "vikor", "consensus"):
        c = [x for x in df.columns if x.lower().startswith(key) and "rank" in x.lower()]
        if key == "consensus":
            c = [x for x in df.columns if x.lower() == "consensus_rank"]
        if c:
            cols[key] = c[0]
    return cols


def run_state(state, props):
    f = FILES[state]
    d = ROOT / f["d"]
    plant = sc.STATES[state]
    rk = pd.read_csv(d / f["rank"])
    if "passes_all" in rk.columns:
        rk = rk[rk["passes_all"] == True]  # noqa: E712
    key = "pcm_id" if "pcm_id" in rk.columns else "name"
    rk = rk.copy()
    rk["pcm_key"] = rk[key]
    own = {}
    if "density_solid_kg_m3" in rk.columns:   # Uttarakhand ranking file carries its own datasheet columns
        own = dict(density=rk["density_solid_kg_m3"].values,
                   cs=rk["Cp_solid_kJ_kgK"].values * 1000.0, cl=rk["Cp_liquid_kJ_kgK"].values * 1000.0,
                   tc=rk["TC_W_mK"].values)
        rk = rk.drop(columns=["density_solid_kg_m3", "Cp_solid_kJ_kgK", "Cp_liquid_kJ_kgK"])
    rk = rk.drop(columns=[c for c in ("TC_solid_WmK",) if c in rk.columns])
    rk = rk.merge(props, on="pcm_key", how="left")
    if own:
        rk["density_solid_kg_m3"] = rk["density_solid_kg_m3"].fillna(pd.Series(own["density"], index=rk.index))
        rk["Cp_solid_JkgK"] = rk["Cp_solid_JkgK"].fillna(pd.Series(own["cs"], index=rk.index))
        rk["Cp_liquid_JkgK"] = rk["Cp_liquid_JkgK"].fillna(pd.Series(own["cl"], index=rk.index))
        rk["TC_solid_WmK"] = rk["TC_solid_WmK"].fillna(pd.Series(own["tc"], index=rk.index))
    assign = pd.read_csv(d / f["assign"])
    sig = pd.read_csv(d / f["sig"])
    sig = sig.rename(columns={sig.columns[0]: "point_id"})
    zc = [c for c in sig.columns if c.endswith("_z")]
    raw = ROOT / f"era5-{state}" / "data" / "raw" / "nasapower"
    if f["prof"]:
        prof = pd.read_csv(d / f["prof"])
        tgt = prof.set_index("cluster_id")["Tm_target_capped_C"] if "Tm_target_capped_C" in prof.columns \
            else prof.set_index("cluster_id")["Tm_target_C"]
    else:
        tgt = rk.groupby("cluster_id")["Tm_target_C"].first()
    rows = []
    for cid in sorted(rk["cluster_id"].unique()):
        pid = medoid(cid, assign, sig, zc)
        df = sc.load_power_year(pid, raw)
        sub = rk[rk["cluster_id"] == cid]
        plain = sc.simulate(df, plant, dict(Tm_C=50.0, latent_heat_kJ_kg=200.0), plain=True)
        for _, r in sub.iterrows():
            res = sc.simulate(df, plant, r.to_dict())
            rows.append(dict(state=state, cluster_id=cid, medoid_point=pid, weather_year=df.attrs["year"],
                             pcm=r[key], Tm_C=r["Tm_C"], latent_heat_kJ_kg=r["latent_heat_kJ_kg"],
                             Tm_target_C=float(tgt[cid]),
                             props_from_datasheet=bool(pd.notna(r.get("density_solid_kg_m3"))),
                             plain_tank_sf=plain["annual_solar_fraction"],
                             **{k: res[k] for k in ("annual_solar_fraction", "hours_target_met", "complete_cycles",
                                                    "mean_melt_fraction", "energy_residual_fraction",
                                                    "max_tank_temp_C", "pcm_mass_kg")},
                             **{f"rank_{k}": r[v] for k, v in rank_cols(sub).items()}))
    return pd.DataFrame(rows)


def analyse(res):
    out = []
    for (st, cid), g in res.groupby(["state", "cluster_id"]):
        row = dict(state=st, cluster_id=cid, n=len(g), sf_min=g.annual_solar_fraction.min(),
                   sf_max=g.annual_solar_fraction.max(), sf_std=g.annual_solar_fraction.std(),
                   plain_tank_sf=g.plain_tank_sf.iloc[0])
        base = (g["Tm_C"] - g["Tm_target_C"]).abs()
        for name, score in [("consensus", -g.get("rank_consensus")), ("topsis", -g.get("rank_topsis")),
                            ("promethee", -g.get("rank_promethee")), ("vikor", -g.get("rank_vikor")),
                            ("gra", -g.get("rank_gra")), ("tm_proximity", -base)]:
            if score is None or g.annual_solar_fraction.std() == 0:
                row[f"rho_{name}"] = np.nan
                continue
            rho, p = spearmanr(score, g.annual_solar_fraction)
            row[f"rho_{name}"] = rho
            if name == "consensus":
                row["p_consensus"] = p
        out.append(row)
    return pd.DataFrame(out)


def main():
    print("Self-tests ...")
    if not sc.self_tests():
        raise SystemExit("self-test failed")
    props = pcm_props()
    allres = []
    for st in FILES:
        print("running", st)
        r = run_state(st, props)
        allres.append(r)
        print(f"  {len(r)} runs; max |energy residual| = {r.energy_residual_fraction.abs().max():.2e}")
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(OUT / "common_physics_results.csv", index=False)
    an = analyse(res)
    an.to_csv(OUT / "common_physics_analysis.csv", index=False)
    pd.set_option("display.width", 250)
    print(an.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
