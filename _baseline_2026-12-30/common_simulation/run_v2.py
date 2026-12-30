"""Run every preregistered v2 experiment and analysis. Writes only common_simulation/outputs_v2/.

    ..\\.venv\\Scripts\\python.exe common_simulation\\run_v2.py             (simulate + analyse)
    ..\\.venv\\Scripts\\python.exe common_simulation\\run_v2.py --analyse   (analyse existing runs)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_common_validation as v1run  # noqa: E402  (reused loaders; its outputs are not written)
import sim_common as sc  # noqa: E402
import sim_v2 as s2  # noqa: E402

OUT = HERE / "outputs_v2"
SEED = 20261223
YEARS = range(2016, 2026)
TN_SECONDARY = "pcm/no_thermal_margin/mcdm_full_rankings.csv"
HASHES = {  # PREREGISTRATION.md section 2
    "era5-rajasthan/data/processed/mcdm_full_rankings.csv": "c76486f9bd511143",
    "era5-tamilnadu/data/processed/pcm/mcdm_full_rankings.csv": "8373108b41ab5fae",
    "era5-tamilnadu/data/processed/pcm/no_thermal_margin/mcdm_full_rankings.csv": "da9c791e3db447e8",
    "era5-uttarakhand/data/processed/pcm/mcdm_full_scores_by_cluster.csv": "3ff7b22de7c9bf14",
    "era5-assam/data/processed/mcdm_full_rankings.csv": "496dcb145cb075b7",  # GRA corrected 2026-12-30 (was 0e3c73e56da4b899)
    "PCM_data/data/PCM_Properties_cleaned_mice_pmm_detailed.csv": "5d3cd0dedb613d91",
}
VARIANTS = {
    "main": {}, "dt30": dict(dt=30.0), "dt15": dict(dt=15.0), "h50": dict(h_w=50.0), "h500": dict(h_w=500.0),
    "r10": dict(r_in=0.010), "r40": dict(r_in=0.040), "v1rule": dict(rule="v1"), "mushy2": dict(mushy=2.0),
    "mushy4": dict(mushy=4.0), "hyst_ds0": {}, "hyst_ds3": {}, "ua1": dict(ua=1.0), "ua4": dict(ua=4.0),
    "nodes3": dict(nodes=3), "nodes10": dict(nodes=10), "added": dict(added_volume=True),
}
FRACTIONS = [0.05, 0.10, 0.20, 0.30, 0.50]
SWEEP_TM = np.arange(35, 71)


def check_hashes():
    for rel, want in HASHES.items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]
        if got != want:
            raise SystemExit(f"frozen input changed: {rel} {got} != {want}")


def designs(state):
    p = sc.STATES[state]
    a = dict(V_L=p["Mw"], Ac=p["Ac"], Tdel=p["Tdel"], draw_total=p["draw_total"])
    if p["pcm_mode"] == "mass":
        a["mass_kg"] = p["pcm_value"]
    else:
        a["vp_L"] = p["pcm_value"] * 1000.0
    common = dict(Tdel=45.0, draw_total=175.0, frac=0.10)
    d = {"a": a, "b": dict(V_L=100.0, Ac=2.0, **common), "c1": dict(V_L=75.0, Ac=1.5, **common),
         "c2": dict(V_L=300.0, Ac=4.0, **common)}
    for t in (45.0, 50.0, 60.0):
        d[f"a_T{int(t)}"] = dict(a, Tdel=t)
    return d


def load_candidates(state, props, datasheet, rank_file=None):
    """Same merge as run_common_validation.run_state, plus freezing point and data flags."""
    f = v1run.FILES[state]
    d = ROOT / f["d"]
    rk = pd.read_csv(d / (rank_file or f["rank"]))
    if "passes_all" in rk.columns:
        rk = rk[rk["passes_all"] == True]  # noqa: E712
    key = "pcm_id" if "pcm_id" in rk.columns else "name"
    rows = []
    prop = props.set_index("pcm_key")
    for _, r in rk.iterrows():
        name = r[key]
        ds = prop.loc[name] if name in prop.index else None

        def pick(col, own_col, default, scale=1.0):
            if ds is not None and pd.notna(ds.get(col)):
                return float(ds[col]), False
            if own_col in r.index and pd.notna(r[own_col]):
                return float(r[own_col]) * scale, False
            return default, True

        rho, x1 = pick("density_solid_kg_m3", "density_solid_kg_m3", sc.DEFAULT_RHO)
        cs, x2 = pick("Cp_solid_JkgK", "Cp_solid_kJ_kgK", sc.DEFAULT_CS, 1000.0)
        cl, x3 = pick("Cp_liquid_JkgK", "Cp_liquid_kJ_kgK", sc.DEFAULT_CL, 1000.0)
        k, x4 = pick("TC_solid_WmK", "TC_W_mK", sc.DEFAULT_TC)
        sub_k = np.nan
        imputed = []
        if name in datasheet.index:
            m = datasheet.loc[name]
            if pd.notna(m["Tm_freezing"]) and not bool(m["Tm_freezing_imputed"]):
                sub_k = max(0.0, float(m["Tm_melting"] - m["Tm_freezing"]))
            imputed = [c for c in ("density_solid", "Cp_solid", "Cp_liquid", "TC_solid", "latent_heat_melting")
                       if bool(m.get(f"{c}_imputed", False))]
        row = dict(state=state, cluster_id=int(r["cluster_id"]), pcm=name, rho=rho, cs=cs, cl=cl, k=k,
                   Tm=float(r["Tm_C"]), L=float(r["latent_heat_kJ_kg"]), supercool_K=sub_k,
                   defaults_used=bool(x1 or x2 or x3 or x4), imputed=";".join(imputed))
        for m_name, col in v1run.rank_cols(rk).items():
            row[f"rank_{m_name}"] = r[col]
        rows.append(row)
    return pd.DataFrame(rows)


def targets(state, rank_df_file=None):
    f = v1run.FILES[state]
    d = ROOT / f["d"]
    if f["prof"]:
        prof = pd.read_csv(d / f["prof"]).set_index("cluster_id")
        col = "Tm_target_capped_C" if "Tm_target_capped_C" in prof.columns else "Tm_target_C"
        return prof[col].to_dict()
    return pd.read_csv(d / f["rank"]).groupby("cluster_id")["Tm_target_C"].first().to_dict()


def regime_points(state, cids):
    f = v1run.FILES[state]
    d = ROOT / f["d"]
    assign = pd.read_csv(d / f["assign"])
    sig = pd.read_csv(d / f["sig"])
    sig = sig.rename(columns={sig.columns[0]: "point_id"})
    zc = [c for c in sig.columns if c.endswith("_z")]
    out = {}
    si = list(v1run.FILES).index(state)
    for cid in cids:
        med = v1run.medoid(cid, assign, sig, zc)
        others = sorted(set(assign.loc[assign["cluster_id"] == cid, "point_id"]) - {med}, key=str)
        rng = np.random.default_rng([SEED, si, int(cid)])
        pick = rng.choice(len(others), size=min(4, len(others)), replace=False)
        out[cid] = [med] + [others[i] for i in sorted(pick)]
    return out


def load_year(state, point, year):
    f = ROOT / f"era5-{state}" / "data" / "raw" / "nasapower" / f"power_{point}_{year}.json"
    if not f.exists():
        return None
    p = json.load(open(f, encoding="utf-8"))["properties"]["parameter"]
    ts = pd.to_datetime(list(p["ALLSKY_SFC_SW_DWN"].keys()), format="%Y%m%d%H", utc=True)
    df = pd.DataFrame({"G": list(p["ALLSKY_SFC_SW_DWN"].values()), "Ta": list(p["T2M"].values())},
                      index=ts).sort_index()
    exp = 8784 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 8760
    if len(df) < exp - 1 or ((df == sc.FILL).sum(axis=1) > 0).mean() >= 0.01:
        return None
    df = df.replace(sc.FILL, np.nan).interpolate(limit_direction="both")
    loc = df.index + pd.Timedelta(hours=sc.TZ_HOURS)
    df["hour"] = loc.hour
    df["date"] = loc.date
    tm = sc.mains_series(df, sc.STATES[state]["mains"])
    return (df["G"].values.astype(float), df["Ta"].values.astype(float),
            df["hour"].values.astype(np.int64), tm.astype(float))


def build_jobs(state, cid, cand):
    """(design, variant, pcm, params, draw) for one regime."""
    jobs = []
    D = designs(state)
    shape = sc.STATES[state]["draw"]()
    pcms = cand[cand.cluster_id == cid].to_dict("records")

    def add(dname, vname, label, design, pcm, **kw):
        jobs.append((dname, vname, label, s2.params(design, pcm, **kw), shape * design["draw_total"]))

    for dname in ("a", "b", "c1", "c2"):
        des = D[dname]
        for vname, kw in VARIANTS.items():
            add(dname, vname, "__water__", des, None, **kw)
            for p in pcms:
                k = dict(kw)
                if vname.startswith("hyst"):
                    miss = 0.0 if vname == "hyst_ds0" else 3.0
                    k["supercool"] = miss if np.isnan(p["supercool_K"]) else p["supercool_K"]
                add(dname, vname, p["pcm"], des, p, **k)
        for fr in FRACTIONS:
            fd = {x: y for x, y in des.items() if x not in ("mass_kg", "vp_L")}
            fd["frac"] = fr
            for p in pcms:
                add(dname, f"frac{int(fr * 100):02d}", p["pcm"], fd, p)
        for tm in SWEEP_TM:
            syn = dict(rho=850.0, cs=2100.0, cl=2300.0, k=0.2, Tm=float(tm), L=200.0)
            add(dname, "sweep", f"Tm{tm}", des, syn)
    for dname in ("a_T45", "a_T50", "a_T60"):
        add(dname, "main", "__water__", D[dname], None)
        for p in pcms:
            add(dname, "main", p["pcm"], D[dname], p)
    return jobs


def simulate_all():
    OUT.mkdir(exist_ok=True)
    tests = [dict(test=n, value=v, limit=lim, passed=ok) for n, v, lim, ok in s2.unit_tests()]
    if not all(t["passed"] for t in tests):
        print(pd.DataFrame(tests).to_string())
        raise SystemExit("unit tests failed")
    props = v1run.pcm_props()
    datasheet = pd.read_csv(v1run.MANUF).drop_duplicates("product").set_index("product")
    cands, points, frames = [], [], []
    for state in v1run.FILES:
        cand = load_candidates(state, props, datasheet)
        if state == "tamilnadu":
            sec = load_candidates(state, props, datasheet, TN_SECONDARY)
            a, b = set(zip(cand.cluster_id, cand.pcm)), set(zip(sec.cluster_id, sec.pcm))
            if a != b:
                raise SystemExit(f"TN secondary ranking has a different candidate set: {a ^ b}")
            cands.append(sec.assign(ranking="no_margin_posthoc"))
        cands.append(cand.assign(ranking="canonical"))
        cids = sorted(cand.cluster_id.unique())
        for cid, pts in regime_points(state, cids).items():
            jobs = build_jobs(state, cid, cand)
            P = np.array([j[3] for j in jobs])
            draw = np.array([j[4] for j in jobs])
            meta = pd.DataFrame([j[:3] for j in jobs], columns=["design", "variant", "pcm"])
            for ip, pt in enumerate(pts):
                used = []
                for y in YEARS:
                    w = load_year(state, pt, y)
                    if w is None:
                        print(f"  skipped {state} {pt} {y} (missing or incomplete)")
                        continue
                    used.append(y)
                    o = s2.run_batch(*w, draw, P)
                    m = meta.copy()
                    m["state"], m["cluster_id"], m["point"], m["year"] = state, cid, pt, y
                    m["aux_kWh"] = o[:, s2.O_AUX] / 3.6e6
                    m["demand_kWh"] = o[:, s2.O_DEM] / 3.6e6
                    m["night_hours"] = o[:, s2.O_NIGHT]
                    m["evening_T_C"] = o[:, s2.O_EVKGT] / np.maximum(o[:, s2.O_EVKG], 1e-9)
                    m["latent_kWh"] = o[:, s2.O_LAT] / 3.6e6
                    m["residual"] = o[:, s2.O_RESID]
                    frames.append(m)
                points.append(dict(state=state, cluster_id=cid, point=pt, medoid=ip == 0, n_years=len(used)))
            print(f"{state} regime {cid}: {len(jobs)} jobs x {len(pts)} points done", flush=True)
    runs = pd.concat(frames, ignore_index=True)
    keys = ["state", "cluster_id", "design", "variant", "pcm"]
    summ = runs.groupby(keys, sort=False)[["aux_kWh", "demand_kWh", "night_hours", "evening_T_C",
                                          "latent_kWh"]].mean().reset_index()
    summ["solar_fraction"] = 1.0 - summ.aux_kWh / summ.demand_kWh
    summ.to_csv(OUT / "summary.csv", index=False)
    main = runs[runs.variant == "main"]
    main[keys + ["point", "year", "aux_kWh"]].to_csv(OUT / "runs_main.csv.gz", index=False)
    pd.concat(cands, ignore_index=True).to_csv(OUT / "candidates.csv", index=False)
    pd.DataFrame(points).to_csv(OUT / "points.csv", index=False)

    # preregistered tests that need real weather
    worst = runs.residual.abs().max()
    tests.append(dict(test="energy balance, every real-weather run (max relative residual)", value=worst,
                      limit=1e-6, passed=worst < 1e-6))
    piv = summ[summ.design.isin(["a", "b", "c1", "c2"])].pivot_table(
        index=["state", "cluster_id", "design", "pcm"], columns="variant", values="aux_kWh")
    for v in ("dt30", "dt15"):
        rel = (piv[v] - piv["main"]).abs() / piv["main"].clip(lower=1e-9)
        tests.append(dict(test=f"time step 60 s vs {v[2:]} s: max relative change in annual E_aux",
                          value=rel.max(), limit=5e-3, passed=rel.max() < 5e-3))
    worst0 = 0.0
    for state in v1run.FILES:
        pt = [p for p in points if p["state"] == state][0]["point"]
        w = load_year(state, pt, 2025)
        for dname, des in designs(state).items():
            z = dict(des, frac=0.0)
            z.pop("mass_kg", None)
            z.pop("vp_L", None)
            syn = dict(rho=850.0, cs=2100.0, cl=2300.0, k=0.2, Tm=45.0, L=200.0)
            P = np.array([s2.params(z, syn), s2.params(des, None)])
            dr = sc.STATES[state]["draw"]() * des["draw_total"]
            o = s2.run_batch(*w, np.array([dr, dr]), P)
            worst0 = max(worst0, abs(o[0, s2.O_AUX] - o[1, s2.O_AUX]) / 3.6e6)
    tests.append(dict(test="PCM mass to 0 equals water tank [kWh/yr]", value=worst0, limit=0.1,
                      passed=worst0 < 0.1))
    tests.append(dict(test="published experiment (RMSE <= 3 K, stored energy <= 10 %)", value=np.nan,
                      limit=np.nan, passed=False))
    pd.DataFrame(tests).to_csv(OUT / "tests.csv", index=False)


if __name__ == "__main__":
    check_hashes()
    if "--analyse" not in sys.argv:
        simulate_all()
    import analyse_v2
    analyse_v2.main()
    import mcdm_audit_v2
    mcdm_audit_v2.main()
    import paper_tables_v2
    paper_tables_v2.main()
