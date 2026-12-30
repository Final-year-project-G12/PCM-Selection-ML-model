"""PREREGISTRATION_v3 section 9: v2 node equations against the Nallusamy charging test (Fetsov 2023, Fig. 7).

Measured points were read by eye at the plot markers of Fig. 7 (about +-1 K and +-1 min). The water
panel axis is printed in C but its values (305 to 343) are kelvin.

Re-implemented here rather than called from sim_v2.run_one because run_one records only one node and
takes flow in at the bottom (hot inflow there would trigger its buoyancy mixing). The charging flow is
taken from the top, so no mixing occurs. check() shows this loop equals run_one on a case both cover.
"""
import numpy as np
import pandas as pd

import sim_v2 as s2
import v3_common as c

NODES, DT = 10, 1.0
T_IN, T0, T_AMB = 343.0 - 273.15, 305.0 - 273.15, 298.0 - 273.15
FLOW_KG_S = 2.0 / 60.0
DIAM, HEIGHT, POROSITY, CAPSULE_D = 0.36, 0.46, 0.5, 0.055
PCM = dict(rho=824.7, cs=1852.0, cl=2360.0, k=0.28, Tm=333.0 - 273.15, L=198.6)
X = (0.25, 0.50, 0.75, 1.00)


def pairs(text):
    return [tuple(map(float, p.split(","))) for p in text.split()]


PCM_PTS = [
    "4,312 9,318.5 13,322 18,325 22,327.5 26,329 31,330.5 36,331.5 40,332.5 45,333 50,333.2 58,333.5 67,334 "
    "71,335.5 76,337 80,338.8 85,340.8 89,341.3 93,341.8 98,342 104,342.5 113,343 130,343",
    "4,307.5 9,313.5 13,318 18,321.3 22,324.3 27,326.5 31,328.3 36,330 40,331 45,331.8 49,332.5 58,333 67,333.5 "
    "76,334 80,335.5 85,336.5 89,338 93,340 98,341 103,342 111,342.5 120,343 130,343",
    "4,306 9,309.5 13,315.3 18,319 22,321.6 27,324 31,326.2 36,327.8 40,329.4 45,330.2 49,331 53,331.8 58,332.5 "
    "67,333.2 76,333.7 85,334 89,334.3 94,334.6 98,335 102,336.3 107,338 111,340 116,341 120,342 125,342.5 133,343",
    "4,305.8 9,306.5 13,310.3 18,315.2 22,318.6 27,321 31,323.6 36,325 40,327 45,328 49,329.4 54,330.2 58,331 "
    "62,331.6 67,332.4 76,333 85,333.5 94,333.6 102,333.9 107,334 111,334.2 116,335 120,336.8 125,339 129,340.7 "
    "133,342 138,342.7 142,343"]
WATER_PTS = [
    "4,335 9,337.7 13,339 18,339.6 22,340 27,340.7 36,341 45,341.2 62,341.3 80,341.5 89,342 98,342.5 107,343",
    "4,316 9,334.5 13,336.7 18,338 22,338.7 27,339.4 31,340.2 36,340.7 45,341 62,341 80,341.3 93,341.7 102,342 "
    "111,342.7 120,343",
    "4,309.5 9,323.8 13,331.5 18,334 22,335.8 27,336.8 31,337.9 36,338.3 40,339 45,339.2 53,339.8 62,340 "
    "76,340.2 89,340.6 102,341 111,341.6 120,342.5 133,343",
    "4,308.5 9,312.8 13,325.3 18,330.5 22,333.3 27,334.8 31,336 36,337 40,337.8 45,338.4 49,338.7 54,339.2 "
    "62,339.7 76,339.9 89,340.3 102,340.7 111,341.3 120,341.8 129,342.4 138,343"]


def nodes_run(p, t_in, t_start, t_amb, kg_s, seconds):
    """Water and PCM node temperatures [C] and enthalpies, inlet node first."""
    n = int(p[s2.P_N])
    Cw = p[s2.P_MW] / n * s2.CW
    cs, cl = p[s2.P_CS] / n, p[s2.P_CL] / n
    t1, t2, e2 = p[s2.P_T1], p[s2.P_T2], p[s2.P_E2] / n
    hA, ua, dt = p[s2.P_HA] / n, p[s2.P_UA] / n, 3600.0 / p[s2.P_NSUB]
    kg, Mn = kg_s * dt, p[s2.P_MW] / n
    Tw = np.full(n, t_start)
    E = np.full(n, cs * (t_start - t1) if t_start < t1 else e2 + cl * (t_start - t2))
    steps = int(round(seconds / dt))
    TW, TP, EH = np.empty((steps, n)), np.empty((steps, n)), np.empty((steps, n))
    for it in range(steps):
        for j in range(n - 1, 0, -1):
            Tw[j] += kg / Mn * (Tw[j - 1] - Tw[j])
        Tw[0] += kg / Mn * (t_in - Tw[0])
        for j in range(n):
            E0 = E[j]
            th = s2.t_curve(E0, t1, t2, 0.0, e2, cs, cl)
            if Tw[j] != th:
                En = s2.pcm_solve(E0, Tw[j], dt * hA, Cw, t1, t2, 0.0, e2, cs, cl)
                Tw[j] -= (En - E0) / Cw
                E[j] = En
        Tw -= ua * (Tw - t_amb) * dt / Cw
        TW[it], EH[it] = Tw, E
        TP[it] = [s2.t_curve(e, t1, t2, 0.0, e2, cs, cl) for e in E]
    return TW, TP, EH


def check():
    """Cold draw from a hot tank (stable in run_one): outlet and last PCM node must agree."""
    p = s2.params(dict(V_L=100.0, Ac=2.0, Tdel=45.0, frac=0.10), s2.TEST_PCM, nodes=5, dt=10.0,
                  tw0=70.0, collector=False)
    zeros = np.zeros(2)
    hour = np.arange(2, dtype=np.int64)
    draw = np.zeros(24)
    draw[:2] = 60.0
    _, tw, e = s2.run_trace((zeros, zeros + 25.0, hour, zeros + 20.0), draw, p)
    TW, _, EH = nodes_run(p, 20.0, 70.0, 25.0, 60.0 / 3600.0, 7200)
    return float(np.abs(TW[:, -1] - tw).max()), float(np.abs(EH[:, -1] * 5 - e).max() / p[s2.P_EL])


def stored(p, tw, tp, curve_lo, curve_hi):
    """Heat stored above the start temperature [MJ] from temperatures at the four positions."""
    lo, hi = curve_lo - 273.15, curve_hi - 273.15
    mp_cs, mp_cl, latent = p[s2.P_CS], p[s2.P_CL], p[s2.P_EL]
    frac = np.clip((tp - lo) / (hi - lo), 0.0, 1.0)
    h = mp_cs * (np.minimum(tp, lo) - T0) + frac * latent + (mp_cs + mp_cl) / 2 * np.clip(tp - lo, 0, hi - lo) \
        + mp_cl * np.maximum(tp - hi, 0)
    return (p[s2.P_MW] * s2.CW * (tw - T0).mean(axis=0) + h.mean(axis=0)) / 1e6


def main():
    meas = {kind: [pairs(t) for t in pts] for kind, pts in (("pcm", PCM_PTS), ("water", WATER_PTS))}
    pd.DataFrame([dict(kind=k, x=X[i], minute=m, T_K=T) for k, v in meas.items() for i, s in enumerate(v)
                  for m, T in s]).to_csv(c.OUT / "nallusamy_digitised.csv", index=False)
    vol = np.pi * DIAM ** 2 / 4 * HEIGHT * 1000.0
    design = dict(V_L=vol, Ac=1.0, Tdel=45.0, vp_L=vol * (1 - POROSITY))
    cases = {"isothermal_333K": dict(mushy=0.0, mid=333.0, curve=(332.0, 334.0)),
             "melting_315_334K": dict(mushy=19.0, mid=324.5, curve=(315.0, 334.0))}
    rows, curves = [], []
    for name, case in cases.items():
        pcm = dict(PCM, Tm=case["mid"] - 273.15)
        p = s2.params(design, pcm, r_in=CAPSULE_D / 2 - s2.T_WALL, mushy=case["mushy"], nodes=NODES, dt=DT,
                      collector=False)
        TW, TP, _ = nodes_run(p, T_IN, T0, T_AMB, FLOW_KG_S, 160 * 60)
        centres = (np.arange(NODES) + 0.5) / NODES
        minute = np.arange(1, TW.shape[0] + 1) * DT / 60.0
        sim = {"pcm": TP, "water": TW}
        err = {}
        for kind, field in sim.items():
            all_err = []
            for i, x in enumerate(X):
                y = np.array([np.interp(x, centres, row) for row in field]) + 273.15
                m, T = np.array(meas[kind][i]).T
                e = np.interp(m, minute, y) - T
                all_err.append(e)
                curves += [dict(case=name, kind=kind, x=x, minute=mm, T_sim_K=np.interp(mm, minute, y))
                           for mm in range(0, 161, 2)]
                rows.append(dict(case=name, quantity=f"{kind} x={x}", rmse_K=np.sqrt(np.mean(e ** 2)),
                                 max_abs_K=np.abs(e).max(), n=len(e)))
            e = np.concatenate(all_err)
            err[kind] = np.sqrt(np.mean(e ** 2))
            rows.append(dict(case=name, quantity=f"{kind} all", rmse_K=err[kind], max_abs_K=np.abs(e).max(), n=len(e)))
        # stored energy at 30, 60, 90 min from temperatures at the four positions, same enthalpy curve
        times = np.array([30.0, 60.0, 90.0])
        grab = {}
        for kind in sim:
            grab[kind, "meas"] = np.array([np.interp(times, *np.array(s).T) for s in meas[kind]]) - 273.15
            grab[kind, "sim"] = np.array([[np.interp(x, centres, sim[kind][int(t * 60 / DT) - 1]) for t in times]
                                          for x in X])
        em = stored(p, grab["water", "meas"], grab["pcm", "meas"], *case["curve"])
        es = stored(p, grab["water", "sim"], grab["pcm", "sim"], *case["curve"])
        for t, a, b in zip(times, em, es):
            rows.append(dict(case=name, quantity=f"stored energy at {t:.0f} min", measured_MJ=a, simulated_MJ=b,
                             rel_error=(b - a) / a))
        rel = np.abs(es / em - 1).max()
        ok = err["water"] <= 3.0 and err["pcm"] <= 3.0 and rel <= 0.10
        rows.append(dict(case=name, quantity="verdict", verdict="pass" if ok else "fail"))
    dT, de = check()
    rows.append(dict(case="code check", quantity="loop vs sim_v2.run_one: max water K, PCM liquid fraction",
                     rmse_K=dT, max_abs_K=de))
    pd.DataFrame(rows).to_csv(c.OUT / "nallusamy_errors.csv", index=False)
    pd.DataFrame(curves).to_csv(c.OUT / "nallusamy_simulated.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
