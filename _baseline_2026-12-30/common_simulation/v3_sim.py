"""PREREGISTRATION_v3 sections 6 (operating check) and 8 (baselines), D3 (45, 50, 60 C).

Same simulator, weather, points and years as v2 (sim_v2.run_batch, main variant). Writes
outputs_v3/sim_*.csv, operating_check.csv, baselines*.csv.
"""
import numpy as np
import pandas as pd

import run_v2 as v2
import sim_common as sc
import sim_v2 as s2
import v3_common as c
import v3_datasheets as ds
import v3_mcdm as m

SEED = 20261225
TEMPS = (45, 50, 60)
BASE_DESIGNS = ["a", "b", "c1", "c2"]
FAIL_BELOW = 0.25
ALBEDO = 0.2


def all_designs(state):
    d = v2.designs(state)
    out = {k: d[k] for k in BASE_DESIGNS}
    for name in BASE_DESIGNS:
        for t in TEMPS:
            out[f"{name}_T{t}"] = dict(d[name], Tdel=float(t))
    return out


def pcm_table():
    """Simulator properties for every candidate of every state (same property rules as v2)."""
    props = v2.v1run.pcm_props()
    datasheet = pd.read_csv(v2.v1run.MANUF).drop_duplicates("product").set_index("product")
    cand = pd.concat([v2.load_candidates(s, props, datasheet) for s in c.STATES], ignore_index=True)
    one = cand.drop_duplicates("pcm").set_index("pcm")[["rho", "cs", "cl", "k", "Tm", "L"]]
    differs = cand.groupby("pcm")[["rho", "cs", "cl", "k", "Tm", "L"]].nunique().max(axis=1) > 1
    return cand, one, sorted(differs[differs].index)


def datasheet_props(one):
    """Datasheet values, including materials that only enter a ranking after the datasheet rerun."""
    out = one.copy()
    for name, v in ds.OVERRIDES.items():
        if name not in out.index:
            continue
        for src, dst in (("Tm_C", "Tm"), ("latent_heat_kJ_kg", "L"), ("TC_W_mK", "k"), ("density_kg_m3", "rho")):
            if src in v:
                out.loc[name, dst] = v[src]
    return out


def tilted(ghi, year, lat, lon):
    """Plane-of-array irradiance, south-facing at tilt = latitude (Erbs split, isotropic sky)."""
    n = len(ghi)
    utc = np.arange(n) + 0.5
    doy = utc // 24 + 1
    solar = (utc % 24) + lon / 15.0
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    omega = np.radians(15.0 * (solar - 12.0))
    phi, beta = np.radians(lat), np.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)
    cosi = np.sin(phi - beta) * np.sin(decl) + np.cos(phi - beta) * np.cos(decl) * np.cos(omega)
    i0 = 1367.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)) * np.maximum(cosz, 0)
    kt = np.clip(np.where(i0 > 0, ghi / np.where(i0 > 0, i0, 1), 0.0), 0.0, 1.0)
    frac = np.where(kt <= 0.22, 1 - 0.09 * kt, np.where(
        kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    dhi = frac * ghi
    beam = cosz > 0.087
    dhi = np.where(beam, dhi, ghi)
    dni = np.where(beam, (ghi - dhi) / np.where(beam, cosz, 1), 0.0)
    return dni * np.maximum(cosi, 0) + dhi * (1 + np.cos(beta)) / 2 + ghi * ALBEDO * (1 - np.cos(beta)) / 2


def liquid_fraction_days(weather, draw, p):
    """(full cycle share of days, mean daily liquid-fraction swing, share of days fully melted)."""
    _, _, e = s2.run_trace(weather, draw, p)
    nsub = int(p[s2.P_NSUB])
    frac = np.clip(e / p[s2.P_EL], 0.0, 1.0)
    day = np.repeat(np.cumsum(weather[2] == 0), nsub)
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    hi = np.maximum.reduceat(frac, starts)
    swing = hi - np.minimum.reduceat(frac, starts)
    full = np.flatnonzero(hi >= 0.99)
    window = 24 * nsub
    low = frac <= 0.01
    next_low = np.full(frac.size + 1, frac.size + window + 1, dtype=np.int64)
    idx = np.where(low, np.arange(frac.size), frac.size + window + 1)
    next_low[:-1] = np.minimum.accumulate(idx[::-1])[::-1]
    melted = frac >= 0.99
    hits = 0
    ends = np.r_[starts[1:], frac.size]
    for d in full:
        first = starts[d] + int(np.argmax(melted[starts[d]:ends[d]]))
        hits += next_low[first] - first <= window
    n = len(starts)
    return hits / n, float(swing.mean()), len(full) / n


def simulate():
    cand, one, differs = pcm_table()
    sheet = datasheet_props(one)
    extra = [n for n in ds.OVERRIDES if n not in one.index]
    if extra:  # materials that enter only through the datasheet rerun: database row + datasheet values
        P = m.PROP.drop_duplicates("product").set_index("product")
        add = pd.DataFrame({n: dict(rho=P.density_solid[n], cs=P.Cp_solid[n] * 1000, cl=P.Cp_liquid[n] * 1000,
                                    k=P.TC_solid[n], Tm=P.Tm_melting[n], L=P.latent_heat_melting[n])
                            for n in extra}).T
        one = pd.concat([one, add])
        sheet = datasheet_props(one)
    names = list(one.index)
    geo = {s: c.population_points(s).set_index("point_id") for s in c.STATES}
    frames, checks = [], []
    for state in c.STATES:
        cids = sorted(cand[cand.state == state].cluster_id.unique())
        D = all_designs(state)
        shape = sc.STATES[state]["draw"]()
        for cid, pts in v2.regime_points(state, cids).items():
            own = cand[(cand.state == state) & (cand.cluster_id == cid)].pcm.tolist()
            entrants = [n for n in names if n in ds.OVERRIDES]
            jobs = []
            for dn, des in D.items():
                draw = shape * des["draw_total"]
                jobs.append((dn, "database", "__water__", s2.params(des, None), draw))
                jobs += [(dn, "database", n, s2.params(des, one.loc[n].to_dict()), draw) for n in names]
                jobs += [(dn, "datasheet", n, s2.params(des, sheet.loc[n].to_dict()), draw) for n in entrants]
            P = np.array([j[3] for j in jobs])
            DR = np.array([j[4] for j in jobs])
            meta = pd.DataFrame([j[:3] for j in jobs], columns=["design", "props", "pcm"])
            tilt_des = v2.designs(state)["a"]
            tP = np.array([s2.params(tilt_des, None)] + [s2.params(tilt_des, one.loc[n].to_dict()) for n in own])
            tdr = np.array([shape * tilt_des["draw_total"]] * len(tP))
            tmeta = pd.DataFrame(dict(design="a_tilted", props="database", pcm=["__water__"] + own))
            # operating check: the regime's own candidates, database and datasheet values
            rerun = m.Regime(state, cid, overrides=ds.overrides_for(m.Regime(state, cid))).names
            check = [(n, "database", one) for n in own] + [(n, "datasheet", sheet) for n in rerun if n in ds.OVERRIDES]
            for ip, pt in enumerate(pts):
                for y in v2.YEARS:
                    w = v2.load_year(state, pt, y)
                    if w is None:
                        continue
                    out = s2.run_batch(*w, DR, P)
                    f = meta.copy()
                    f["aux_kWh"] = out[:, s2.O_AUX] / 3.6e6
                    tw = (tilted(w[0], y, geo[state].lat[pt], geo[state].lon[pt]),) + w[1:]
                    tout = s2.run_batch(*tw, tdr, tP)
                    g = tmeta.copy()
                    g["aux_kWh"] = tout[:, s2.O_AUX] / 3.6e6
                    f = pd.concat([f, g], ignore_index=True)
                    f["state"], f["cluster_id"], f["point"], f["year"] = state, cid, pt, y
                    frames.append(f)
                    if ip == 0:  # operating check at the medoid point, all years
                        for dn in [f"{a}_T{t}" for a in ("a", "b") for t in TEMPS]:
                            des = D[dn]
                            dr = shape * des["draw_total"]
                            for n, which, table in check:
                                full, swing, melt = liquid_fraction_days(w, dr, s2.params(des, table.loc[n].to_dict()))
                                checks.append(dict(state=state, cluster_id=cid, design=dn, props=which, pcm=n, year=y,
                                                   full_cycle_share=full, mean_daily_swing=swing,
                                                   full_melt_share=melt))
            print(f"{state} regime {cid} done", flush=True)
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(c.OUT / "sim_runs.csv.gz", index=False)
    op = pd.DataFrame(checks).groupby(["state", "cluster_id", "design", "props", "pcm"], sort=False)[
        ["full_cycle_share", "mean_daily_swing", "full_melt_share"]].mean().reset_index()
    op["fails"] = op.full_cycle_share < FAIL_BELOW
    op.to_csv(c.OUT / "operating_check.csv", index=False)
    pd.Series(differs, name="pcm_with_different_properties_between_states").to_csv(
        c.OUT / "sim_property_conflicts.csv", index=False)


def analyse():
    runs = pd.read_csv(c.OUT / "sim_runs.csv.gz")
    cand, one, _ = pcm_table()
    old = pd.read_csv(c.HERE / "outputs_v2" / "regime_results.csv")
    delta_v2 = old.groupby(["state", "cluster_id", "design"]).delta_kWh.first()
    feas, ranks, filed = {}, {}, {}
    for state, cid, _r in m.regimes(False):
        g = m.Regime(state, cid)
        names, r, _ = g.rank(g.file_weights())
        feas[state, cid] = names
        ranks[state, cid] = dict(zip(names, r["consensus"][0]))
    regimes = list(feas)
    everywhere = set.intersection(*[set(v) for v in feas.values()])

    def best_common(keys):
        common = set.intersection(*[set(feas[k]) for k in keys])
        if not common:
            return None
        return min(sorted(common), key=lambda n: np.mean([ranks[k][n] for k in keys]))

    rng = np.random.default_rng(SEED)
    rows = []
    designs = BASE_DESIGNS + [f"{a}_T{t}" for a in BASE_DESIGNS for t in TEMPS] + ["a_tilted"]
    mean_all = runs[runs.props == "database"].groupby(["design", "pcm", "state", "cluster_id"]).aux_kWh.mean()
    best_single = {}
    for dn in designs:
        if dn == "a_tilted":
            continue
        t = mean_all.loc[dn].drop("__water__", level=0).unstack([1, 2])
        best_single[dn] = (t - t.min()).mean(axis=1).idxmin()
    for (state, cid), own in feas.items():
        cc = cand[(cand.state == state) & (cand.cluster_id == cid)].set_index("pcm").loc[own]
        target = m.Regime(state, cid).target
        state_keys = [k for k in regimes if k[0] == state]
        single_state = best_common(state_keys)
        single_all = best_common(regimes)
        for dn in designs:
            g = runs[(runs.state == state) & (runs.cluster_id == cid) & (runs.design == dn)
                     & (runs.props == "database")]
            if not len(g):
                continue
            grid = g.set_index(["pcm", "point", "year"]).aux_kWh.unstack(["point", "year"])
            avail = [n for n in grid.index if n != "__water__"]
            G = {n: grid.loc[n].unstack("year").values for n in avail}
            npt, ny = next(iter(G.values())).shape
            B = 10_000
            wp = np.stack([np.bincount(r, minlength=npt) for r in rng.integers(0, npt, (B, npt))]) / npt
            wy = np.stack([np.bincount(r, minlength=ny) for r in rng.integers(0, ny, (B, ny))]) / ny
            boot = {n: np.einsum("py,bp,by->b", v, wp, wy, optimize=True) for n, v in G.items()}
            aux = pd.Series({n: G[n].mean() for n in avail})
            floor_set = aux.loc[own]
            boot_min = np.min([boot[n] for n in own], axis=0)
            base_design = dn.split("_")[0]
            delta = delta_v2.get((state, cid, base_design), 5.0)
            tm_gap = (cc.Tm - target).abs()
            picks = {
                "framework_top1": [n for n in own if ranks[state, cid][n] == min(ranks[state, cid].values())],
                "tm_closest": list(tm_gap.index[tm_gap == tm_gap.min()]),
                "latent_max": list(cc.index[cc.L == cc.L.max()]),
                "vol_latent_max": list((cc.L * cc.rho).pipe(lambda s: s.index[s == s.max()])),
                "random_feasible": list(own),
                "single_pcm_in_state": [single_state] if single_state in avail else [],
                "single_pcm_all_states": [single_all] if single_all in avail else [],
                "best_single_simulated_upper_bound": [best_single[dn]] if dn in best_single else [],
            }
            fw = np.mean([boot[n] for n in picks["framework_top1"]], axis=0) - boot_min
            fw_point = aux.loc[picks["framework_top1"]].mean() - floor_set.min()
            for method, p in picks.items():
                if not p:
                    continue
                reg = np.mean([boot[n] for n in p], axis=0) - boot_min
                point = aux.loc[p].mean() - floor_set.min()
                diff = reg - fw
                rows.append(dict(state=state, cluster_id=cid, design=dn, method=method, n_feasible=len(own),
                                 pick="(mean of all feasible)" if method == "random_feasible" else "; ".join(p),
                                 pick_feasible_here=all(n in own for n in p),
                                 regret_kWh=point, regret_lo=np.percentile(reg, 2.5),
                                 regret_hi=np.percentile(reg, 97.5), minus_framework_kWh=point - fw_point,
                                 minus_framework_lo=np.percentile(diff, 2.5),
                                 minus_framework_hi=np.percentile(diff, 97.5),
                                 delta_kWh=delta, spread_kWh=floor_set.max() - floor_set.min(),
                                 water_minus_best_kWh=grid.loc["__water__"].mean() - floor_set.min()
                                 if "__water__" in grid.index else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(c.OUT / "baselines_regime.csv", index=False)

    st = []
    for (state, dn, method), g in r[r.method != "framework_top1"].groupby(["state", "design", "method"]):
        if state == "assam":
            g = g[g.cluster_id != 2]  # C1 and C2 share weather: counted once
        adds = (g.minus_framework_kWh > g.delta_kWh)
        worse = (g.minus_framework_kWh < -g.delta_kWh)
        st.append(dict(state=state, design=dn, baseline=method, regimes=len(g), regimes_framework_better=int(adds.sum()),
                       regimes_framework_worse=int(worse.sum()), mean_baseline_minus_framework_kWh=
                       g.minus_framework_kWh.mean(), mean_delta_kWh=g.delta_kWh.mean(),
                       mean_spread_kWh=g.spread_kWh.mean(), mean_candidates=g.n_feasible.mean(),
                       statement="adds information" if adds.sum() > len(g) / 2 else "no added value shown"))
    pd.DataFrame(st).to_csv(c.OUT / "baselines_state.csv", index=False)
    pd.DataFrame([dict(material_feasible_in_all_regimes="; ".join(sorted(everywhere)) or "none")]).to_csv(
        c.OUT / "single_pcm_note.csv", index=False)

    # reproduction of v2 (same jobs, main variant)
    v = pd.read_csv(c.HERE / "outputs_v2" / "summary.csv")
    v = v[(v.variant == "main") & v.design.isin(BASE_DESIGNS)]
    new = runs[(runs.props == "database") & runs.design.isin(BASE_DESIGNS)].groupby(
        ["state", "cluster_id", "design", "pcm"], as_index=False).aux_kWh.mean()
    j = v.merge(new, on=["state", "cluster_id", "design", "pcm"], suffixes=("_v2", "_v3"))
    print("v2 reproduction: rows", len(j), "max |diff| kWh", float((j.aux_kWh_v2 - j.aux_kWh_v3).abs().max()))
    j.assign(diff=j.aux_kWh_v3 - j.aux_kWh_v2)[["state", "cluster_id", "design", "pcm", "aux_kWh_v2", "aux_kWh_v3",
                                                "diff"]].to_csv(c.OUT / "sim_v2_reproduction.csv", index=False)


if __name__ == "__main__":
    import sys
    if "--analyse" not in sys.argv:
        simulate()
    analyse()
