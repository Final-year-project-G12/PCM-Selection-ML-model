"""Task point 3: required heat storage and melting window from demand and tank temperature.

E_evening = draw_after_17h [kg/day] * 4.186 * (T_del - T_mains) kJ;  L_required = 0.5 * E_evening / m_PCM
(SHARE_PCM = 0.5 as in 04b_climate_signature.py). The reachable tank temperature comes from a
water-only run of each design at the regime medoid (daily maximum of the outlet node).
"""
import numpy as np
import pandas as pd

import run_v2 as v2
import sim_common as sc
import sim_v2 as s2
import v3_common as c

SHARE_PCM, RHO_PCM = 0.5, 900.0


def pcm_mass(des):
    if "mass_kg" in des:
        return des["mass_kg"]
    vp_L = des["frac"] * des["V_L"] if "frac" in des else des["vp_L"]
    return vp_L * RHO_PCM / 1000.0


def main():
    need, reach = [], []
    for state in c.STATES:
        cids = sorted(c.assignments(state).cluster_id.unique())
        shape = sc.STATES[state]["draw"]()
        evening = shape[17:].sum() / shape.sum()
        D = v2.designs(state)
        for cid, pts in v2.regime_points(state, cids).items():
            weather = [w for w in (v2.load_year(state, pts[0], y) for y in v2.YEARS) if w is not None]
            mains = float(np.mean([w[3].mean() for w in weather]))
            for name in ("a", "b"):
                des = D[name]
                mass = pcm_mass(des)
                for tdel in (45.0, 50.0, 60.0):
                    e_day = des["draw_total"] * 4.186 * (tdel - mains) / 1000.0
                    need.append(dict(state=state, cluster_id=cid, design=name, T_del_C=tdel, T_mains_C=mains,
                                     draw_L_day=des["draw_total"], evening_share=evening, demand_MJ_day=e_day,
                                     evening_demand_MJ=e_day * evening, pcm_mass_kg=mass,
                                     L_required_kJ_kg=SHARE_PCM * e_day * evening * 1000.0 / mass))
                p = s2.params(des, None)
                tops = []
                for w in weather:
                    _, tw, _ = s2.run_trace(w, shape * des["draw_total"], p)
                    tops.append(tw[: tw.size // 1440 * 1440].reshape(-1, 1440).max(axis=1))
                top = np.concatenate(tops)
                row = dict(state=state, cluster_id=cid, design=name, days=top.size,
                           daily_max_p10_C=np.percentile(top, 10), daily_max_median_C=np.median(top),
                           daily_max_p90_C=np.percentile(top, 90))
                for t in (45, 50, 55, 58, 60):
                    row[f"share_days_above_{t}C"] = float((top >= t).mean())
                reach.append(row)
    pd.DataFrame(need).to_csv(c.OUT / "storage_requirement.csv", index=False)
    pd.DataFrame(reach).to_csv(c.OUT / "tank_temperature_reach.csv", index=False)
    print(pd.DataFrame(reach).round(2).to_string(index=False))
    n = pd.DataFrame(need)
    print(n[n.T_del_C == 45][["state", "cluster_id", "design", "T_mains_C", "demand_MJ_day", "evening_demand_MJ",
                              "L_required_kJ_kg"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
