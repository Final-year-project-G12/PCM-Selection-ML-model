"""Common-plant simulation of the unified Top-3 (see SIM_PROTOCOL.md). Writes o1_uniform/outputs/sim/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import o1_config as cfg
import run as o1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common_simulation"))
import run_common_validation as v1  # noqa: E402
import run_v2  # noqa: E402
import sim_common as sc  # noqa: E402
import sim_v2 as s2  # noqa: E402

OUT = HERE / "outputs" / "sim"


def pcm_table():
    """Properties for every PCM name, with the simulator defaults where the datasheet has none."""
    d = pd.read_csv(v1.MANUF).drop_duplicates("product").set_index("product")
    rows = {n: dict(Tm=r.Tm_melting, L=r.latent_heat_melting, rho=r.density_solid,
                    cs=r.Cp_solid * 1000, cl=r.Cp_liquid * 1000, k=r.TC_solid,
                    # freezing hysteresis: measured where available, else 3 K (as preregistration v2)
                    sc_K=3.0 if (pd.isna(r.Tm_freezing) or r.Tm_freezing_imputed)
                    else max(0.0, r.Tm_melting - r.Tm_freezing)) for n, r in d.iterrows()}
    return rows


def props(table, name, tm, latent):
    base = table.get(name, {})
    fill = dict(rho=sc.DEFAULT_RHO, cs=sc.DEFAULT_CS, cl=sc.DEFAULT_CL, k=sc.DEFAULT_TC)
    out = {k: (base[k] if pd.notna(base.get(k)) else v) for k, v in fill.items()}
    return dict(out, Tm=float(tm), L=float(latent))


def medoid_and_others(p, state, cid):
    """Medoid on standardised climate values (same rule in every state), then 4 seeded others."""
    g = p[p.cluster_id == cid].set_index("point_id")[["Ta_mean", "kt_daily_mean", "kt_worst_month"]]
    z = (g - g.mean()) / g.std(ddof=0).replace(0, 1)
    med = (z ** 2).sum(axis=1).idxmin()
    others = sorted(set(g.index) - {med}, key=str)
    rng = np.random.default_rng([20261223, cfg.STATES.index(state), int(cid)])
    pick = rng.choice(len(others), size=min(4, len(others)), replace=False)
    return [med] + [others[i] for i in sorted(pick)]


def old_top1(state):
    if state == "uttarakhand":
        return {}
    d = HERE.parent / v1.FILES[state]["d"]
    rk = pd.read_csv(d / v1.FILES[state]["rank"])
    key = "pcm_id" if "pcm_id" in rk.columns else "name"
    return {int(r.cluster_id): (r[key], r.Tm_C, r.latent_heat_kJ_kg)
            for _, r in rk[rk.consensus_rank == 1].iterrows()}


def load_year(state, point, year, offset=0.0):
    sc.STATES[state]["mains"] = "ta-2"          # loader needs a known rule; replaced below
    w = run_v2.load_year(state, point, year)
    if w is None:
        return None
    g, ta, hour, tm = w
    return g, ta, hour, tm + 2.0 + offset       # mains = daily mean air temperature (+ sensitivity offset)


def main(offset=None):
    """offset: mains sensitivity, headline delivery only, same PCMs as the headline run."""
    global OUT
    if offset is not None:
        OUT = OUT.with_name(f"sim_mains{offset:+.0f}")
    OUT.mkdir(parents=True, exist_ok=True)
    table, shape = pcm_table(), sc.bimodal_draw_fractions()
    frames = []
    for state in cfg.STATES:
        s = cfg.settings(state)
        p = o1.points(state)
        for delivery in sorted({s["delivery_C"], *(s["sensitivity_C"] if offset is None else ())}):
            top = pd.read_csv(HERE / "outputs" / state / f"d{delivery:.0f}" / "top3.csv")
            old = old_top1(state)
            design = dict(V_L=100.0, Ac=2.0, Tdel=delivery, mass_kg=s["pcm_mass_kg"])
            draw = shape * s["daily_draw_L"]
            for cid in sorted(p.cluster_id.unique()):
                cases = [("water", "-", None)]
                for _, r in top[top.cluster_id == cid].sort_values("consensus_rank").head(3).iterrows():
                    cases.append((f"new{len(cases)}", r.pcm_id,
                                  props(table, r.pcm_id, r.Tm_C, r.latent_heat_kJ_kg)))
                if cid in old:
                    n, tm, lat = old[cid]
                    cases.append(("old1", n, props(table, n, tm, lat)))
                P = [s2.params(design, c[2]) for c in cases]
                for c in cases[1:]:     # same PCMs again with supercooling
                    P.append(s2.params(design, c[2], supercool=table.get(c[1], {}).get("sc_K", 3.0)))
                cases = cases + [(c[0] + "_sc", c[1], c[2]) for c in cases[1:]]
                P = np.array(P)
                D = np.array([draw] * len(cases))
                for point in medoid_and_others(p, state, cid):
                    for year in run_v2.YEARS:
                        w = load_year(state, point, year, offset or 0.0)
                        if w is None:
                            continue
                        o = s2.run_batch(*w, D, P)
                        frames.append(pd.DataFrame(dict(
                            state=state, delivery_C=delivery, cluster_id=cid, point=point, year=year,
                            case=[c[0] for c in cases], pcm=[c[1] for c in cases],
                            aux_kWh=o[:, s2.O_AUX] / 3.6e6, demand_kWh=o[:, s2.O_DEM] / 3.6e6,
                            residual=o[:, s2.O_RESID])))
            print(state, delivery, "done", flush=True)
    runs = pd.concat(frames, ignore_index=True)
    assert runs.residual.abs().max() < 1e-6, "energy balance"
    keys = ["state", "delivery_C", "cluster_id", "case", "pcm"]
    t = runs.groupby(keys, sort=False)[["aux_kWh", "demand_kWh"]].mean().reset_index()
    water = t[t.case == "water"].set_index(keys[:3]).aux_kWh
    t["gain_vs_water_kWh"] = water.loc[pd.MultiIndex.from_frame(t[keys[:3]])].values - t.aux_kWh
    t["solar_fraction"] = 1 - t.aux_kWh / t.demand_kWh
    t["gain_pct_demand"] = 100 * t.gain_vs_water_kWh / t.demand_kWh
    t.to_csv(OUT / "summary.csv", index=False)
    runs.to_csv(OUT / "runs.csv.gz", index=False)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else None)
