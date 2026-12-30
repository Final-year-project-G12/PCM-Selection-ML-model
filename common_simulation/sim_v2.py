"""v2 PCM solar-water-heater model (PREREGISTRATION.md section 3). v1 (sim_common.py) is unchanged.

Differences from v1:
  * equal total volume: PCM displaces water (the old added-volume case is a flag);
  * h*A from a stated spherical-capsule geometry, water film + wall + PCM conduction in series;
  * PCM node solved fully implicitly on a piecewise-linear enthalpy curve (no clipping), with
    optional mushy range and hysteresis (separate heating and cooling curves);
  * 1..N water nodes (collector loop + draw advection + buoyancy mixing when N > 1);
  * the hourly draw is spread over the sub-steps of its hour (needed when a draw exceeds the
    water left in the tank).

Not modelled: tempering valve (draw mass is fixed), capsule-wall heat capacity and wall volume,
natural convection inside the capsule, charge/discharge difference in PCM conductivity.

Run `python sim_v2.py` to execute the tests.
"""
import numpy as np
from numba import njit, prange

CW = 4186.0
RHO_W = 1.0            # kg/L
ETA0 = 0.70
UL_HWB = 5.0
T_MAX = 90.0
K_AL = 205.0
T_WALL = 0.0008
M_COL_PER_M2 = 0.02    # collector flow [kg/s/m2], used only when nodes > 1

# parameter columns
(P_MW, P_N, P_AC, P_EL, P_CS, P_CL, P_T1, P_T2, P_E2, P_D, P_HA, P_TDEL, P_UA, P_NSUB,
 P_TW0, P_E0, P_COL) = range(17)
NPAR = 17
# output columns
(O_AUX, O_DEM, O_NIGHT, O_EVKGT, O_EVKG, O_LAT, O_EIN, O_RESID, O_TWMAX) = range(9)
NOUT = 9


def capsule_hA(vp_m3, k_pcm, h_w=200.0, r_in=0.025):
    """Total h*A [W/K] of spherical capsules holding vp_m3 of PCM, referred to the outer area."""
    r_o = r_in + T_WALL
    n = vp_m3 / (4.0 / 3.0 * np.pi * r_in ** 3)
    a_o = n * 4.0 * np.pi * r_o ** 2
    res = (1.0 / h_w + r_o * T_WALL / (K_AL * r_in) + r_in / (5.0 * k_pcm) * (r_o / r_in) ** 2)
    return a_o / res


def v1_hA(vp_m3, k_pcm):
    return 800.0 * (k_pcm / 0.2) * vp_m3 * 100.0


def params(design, pcm, *, h_w=200.0, r_in=0.025, rule="capsule", mushy=0.0, supercool=0.0,
           ua=2.0, nodes=1, dt=60.0, added_volume=False, tw0=np.nan, e0=np.nan, collector=True):
    """design: V_L, Ac, Tdel, and one of vp_L / mass_kg / frac. pcm: dict or None (water tank)."""
    V = design["V_L"]
    if pcm is None:
        rho, cs, cl, k, Tm, L = 850.0, 2100.0, 2300.0, 0.2, 50.0, 200.0
        vp = 1e-9
    else:
        rho, cs, cl, k = pcm["rho"], pcm["cs"], pcm["cl"], pcm["k"]
        Tm, L = pcm["Tm"], pcm["L"]
        if "frac" in design:
            vp = design["frac"] * V / 1000.0
        elif "mass_kg" in design:
            vp = design["mass_kg"] / rho
        else:
            vp = design["vp_L"] / 1000.0
        vp = max(vp, 1e-9)
    mp = rho * vp
    mw = V * RHO_W - (0.0 if (added_volume or vp <= 1e-9) else vp * 1000.0 * RHO_W)
    hA = v1_hA(vp, k) if rule == "v1" else capsule_hA(vp, k, h_w, r_in)
    EL = L * 1000.0 * mp
    p = np.empty(NPAR)
    p[P_MW], p[P_N], p[P_AC], p[P_EL] = mw, nodes, design["Ac"], EL
    p[P_CS], p[P_CL] = mp * cs, mp * cl
    p[P_T1], p[P_T2] = Tm - mushy / 2.0, Tm + mushy / 2.0
    p[P_E2] = EL + mp * 0.5 * (cs + cl) * mushy
    p[P_D], p[P_HA], p[P_TDEL], p[P_UA] = supercool, hA, design["Tdel"], ua
    p[P_NSUB], p[P_TW0], p[P_E0], p[P_COL] = round(3600.0 / dt), tw0, e0, float(collector)
    return p


@njit(cache=True)
def t_curve(E, t1, t2, e1, e2, cs, cl):
    if E <= e1:
        return t1 + (E - e1) / cs
    if E >= e2:
        return t2 + (E - e2) / cl
    return t1 + (t2 - t1) * (E - e1) / (e2 - e1)


@njit(cache=True)
def pcm_solve(E0, Tw, k, Cw, t1, t2, e1, e2, cs, cl):
    """Backward Euler: (E - E0)(1 + k/Cw) + k*Tp(E) - k*Tw = 0, monotone in E."""
    r = 1.0 + k / Cw
    rhs = E0 * r + k * Tw
    if (e1 - E0) * r + k * t1 - k * Tw >= 0.0:
        return (rhs - k * t1 + k * e1 / cs) / (r + k / cs)
    if (e2 - E0) * r + k * t2 - k * Tw <= 0.0:
        return (rhs - k * t2 + k * e2 / cl) / (r + k / cl)
    s = (t2 - t1) / (e2 - e1)
    return (rhs - k * t1 + k * s * e1) / (r + k * s)


@njit(cache=True)
def run_one(ghi, tamb, hour, tmains, draw, p, out, tr_tw, tr_e):
    n = int(p[P_N])
    Mn = p[P_MW] / n
    Cwn = Mn * CW
    Ac = p[P_AC]
    EL = p[P_EL]
    cs = p[P_CS] / n
    cl = p[P_CL] / n
    t1 = p[P_T1]
    t2 = p[P_T2]
    e2 = p[P_E2] / n
    d = p[P_D]
    e1c = -cs * d
    e2c = e2 - cl * d
    hA = p[P_HA] / n
    Tdel = p[P_TDEL]
    ua = p[P_UA] / n
    nsub = int(p[P_NSUB])
    dt = 3600.0 / nsub
    collector = p[P_COL] > 0.5

    Tw = np.empty(n)
    E = np.empty(n)
    start = p[P_TW0] if not np.isnan(p[P_TW0]) else tmains[0] + 10.0
    for j in range(n):
        Tw[j] = start
        if not np.isnan(p[P_E0]):
            E[j] = p[P_E0] / n
        elif start < t1:
            E[j] = cs * (start - t1)
        elif start > t2:
            E[j] = e2 + cl * (start - t2)
        else:
            E[j] = e2 * (start - t1) / (t2 - t1) if t2 > t1 else 0.0
    stored0 = 0.0
    for j in range(n):
        stored0 += Cwn * Tw[j] + E[j]

    aux = 0.0
    dem = 0.0
    night = 0
    evkgt = 0.0
    evkg = 0.0
    lat = 0.0
    ein = 0.0
    eloss = 0.0
    edraw = 0.0
    twmax = start
    it = 0
    trace = tr_tw.shape[0] > 0
    for i in range(ghi.shape[0]):
        h = hour[i]
        kg = draw[h] / nsub
        tm = tmains[i]
        for s in range(nsub):
            # collector
            if collector:
                Tin = Tw[0]
                q = Ac * (ETA0 * ghi[i] - UL_HWB * (Tin - tamb[i]))
                if q > 0.0 and Tw[n - 1] < T_MAX:
                    if n == 1:
                        Tw[0] += q * dt / Cwn
                    else:
                        m = M_COL_PER_M2 * Ac * dt
                        tout = Tin + q * dt / (m * CW)
                        for j in range(n - 1):
                            Tw[j] += m / Mn * (Tw[j + 1] - Tw[j])
                        Tw[n - 1] += m / Mn * (tout - Tw[n - 1])
                    ein += q * dt
            # draw
            if kg > 0.0:
                top = Tw[n - 1]
                aux += kg * CW * max(0.0, Tdel - top)
                dem += kg * CW * max(0.0, Tdel - tm)
                edraw += kg * CW * (top - tm)
                if h >= 17:
                    evkgt += kg * top
                    evkg += kg
                for j in range(n - 1, 0, -1):
                    Tw[j] += kg / Mn * (Tw[j - 1] - Tw[j])
                Tw[0] += kg / Mn * (tm - Tw[0])
            # PCM exchange
            for j in range(n):
                E0 = E[j]
                th = t_curve(E0, t1, t2, 0.0, e2, cs, cl)
                if Tw[j] > th:
                    En = pcm_solve(E0, Tw[j], dt * hA, Cwn, t1, t2, 0.0, e2, cs, cl)
                elif Tw[j] < t_curve(E0, t1 - d, t2 - d, e1c, e2c, cs, cl):
                    En = pcm_solve(E0, Tw[j], dt * hA, Cwn, t1 - d, t2 - d, e1c, e2c, cs, cl)
                else:
                    En = E0
                Tw[j] -= (En - E0) / Cwn
                if En < E0 and EL > 0.0:
                    lat += max(0.0, min(E0, e2) - max(En, 0.0)) * EL / p[P_E2]
                E[j] = En
            # losses
            for j in range(n):
                lj = ua * (Tw[j] - tamb[i]) * dt
                Tw[j] -= lj / Cwn
                eloss += lj
            # buoyancy: mix unstable neighbours (warmer below cooler)
            if n > 1:
                again = True
                while again:
                    again = False
                    j = 0
                    while j < n - 1:
                        hi = j
                        tot = Tw[j]
                        while hi < n - 1 and tot / (hi - j + 1) > Tw[hi + 1] + 1e-9:
                            hi += 1
                            tot += Tw[hi]
                        if hi > j:
                            for m2 in range(j, hi + 1):
                                Tw[m2] = tot / (hi - j + 1)
                            again = True
                        j = hi + 1
            if trace:
                tr_tw[it] = Tw[n - 1]
                tr_e[it] = E[n - 1] * n
                it += 1
        top = Tw[n - 1]
        if top > twmax:
            twmax = top
        if ghi[i] <= 0.0 and top >= Tdel:
            night += 1
    stored1 = 0.0
    for j in range(n):
        stored1 += Cwn * Tw[j] + E[j]
    out[O_AUX] = aux
    out[O_DEM] = dem
    out[O_NIGHT] = night
    out[O_EVKGT] = evkgt
    out[O_EVKG] = evkg
    out[O_LAT] = lat
    out[O_EIN] = ein
    out[O_RESID] = (ein - eloss - edraw - (stored1 - stored0)) / max(abs(ein), abs(edraw), 1e6)
    out[O_TWMAX] = twmax


@njit(parallel=True, cache=True)
def run_batch(ghi, tamb, hour, tmains, draw, P):
    """Many jobs on one weather series. draw: (n_jobs, 24) kg per hour of day."""
    out = np.empty((P.shape[0], NOUT))
    empty = np.empty(0)
    for q in prange(P.shape[0]):
        run_one(ghi, tamb, hour, tmains, draw[q], P[q], out[q], empty, empty)
    return out


def run_trace(weather, draw, p):
    ghi, tamb, hour, tmains = weather
    nt = ghi.shape[0] * int(p[P_NSUB])
    out, tw, e = np.empty(NOUT), np.empty(nt), np.empty(nt)
    run_one(ghi, tamb, hour, tmains, draw, p, out, tw, e)
    return out, tw, e


# ---------------------------------------------------------------- tests
def synthetic_weather(days=365):
    t = np.arange(days * 24)
    hour = (t % 24).astype(np.int64)
    ghi = np.maximum(0.0, 800.0 * np.sin(np.pi * (hour - 6) / 12.0)) * (hour >= 6) * (hour <= 18)
    tamb = 25.0 + 6.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    return ghi.astype(float), tamb.astype(float), hour, np.full(t.size, 22.0)


TEST_PCM = dict(rho=850.0, cs=2100.0, cl=2300.0, k=0.2, Tm=45.0, L=200.0)
TEST_DESIGN = dict(V_L=100.0, Ac=2.0, Tdel=45.0, frac=0.10)


def unit_tests():
    """Tests that need no project data. Returns a list of (name, value, limit, passed)."""
    res = []
    draw = np.zeros(24)
    draw[7] = draw[19] = 87.5
    w = synthetic_weather()

    worst = 0.0
    for kw in (dict(), dict(nodes=10), dict(mushy=2.0), dict(supercool=3.0),
               dict(nodes=3, mushy=4.0, ua=4.0)):
        o = run_batch(*w, draw[None, :], params(TEST_DESIGN, TEST_PCM, **kw)[None, :])[0]
        worst = max(worst, abs(o[O_RESID]))
    res.append(("energy balance with draws, losses, cooling (residual/collector energy)", worst, 1e-6, worst < 1e-6))

    # closed tank (no sun, no draw, no loss): analytic exponential while the PCM is on the plateau
    dark = synthetic_weather(3)
    zero = np.zeros(24)
    Tm = TEST_PCM["Tm"]
    for name, dT, e0_frac in (("melting", 20.0, 0.0), ("freezing", -20.0, 1.0)):
        p = params(TEST_DESIGN, TEST_PCM, ua=0.0, collector=False, tw0=Tm + dT)
        p[P_E0] = e0_frac * p[P_EL]
        _, tw, e = run_trace(dark, zero, p)
        dt = 3600.0 / p[P_NSUB]
        mf = e / p[P_EL]
        on = (mf > 1e-9) & (mf < 1 - 1e-9)
        stop = int(np.argmin(on)) if not on.all() else on.size
        t = dt * np.arange(1, stop + 1)
        exact = Tm + dT * np.exp(-p[P_HA] * t / (p[P_MW] * CW))
        err = np.abs(tw[:stop] - exact).max() if stop > 10 else np.inf
        res.append((f"plateau {name}: water temperature vs analytic solution [K]", err, 0.1, err < 0.1))
        tp = np.array([t_curve(x, p[P_T1], p[P_T2], 0.0, p[P_E2], p[P_CS], p[P_CL]) for x in e[::20]])
        inside = (mf[::20] > 1e-9) & (mf[::20] < 1 - 1e-9)
        dev = np.abs(tp[inside] - Tm).max()
        res.append((f"plateau {name}: PCM temperature minus Tm [K]", dev, 0.01, dev < 0.01))

    p = params(TEST_DESIGN, TEST_PCM, ua=0.0, collector=False, tw0=Tm - 15.0)
    p[P_E0] = p[P_EL]
    _, tw, e = run_trace(synthetic_weather(30), zero, p)
    heat_to_water = p[P_MW] * CW * (tw[-1] - (Tm - 15.0))
    latent = heat_to_water - p[P_CS] * (Tm - tw[-1])
    err = abs(latent / p[P_EL] - 1.0)
    res.append(("latent heat returned on full freeze (relative error)", err, 1e-3,
                err < 1e-3 and e[-1] < 0.0))

    bound = 0.0
    for k in (1e2, 1e5, 1e9):
        vp = 0.01
        r_o = 0.025 + T_WALL
        a_o = vp / (4 / 3 * np.pi * 0.025 ** 3) * 4 * np.pi * r_o ** 2
        limit = a_o / (1 / 200.0 + r_o * T_WALL / (K_AL * 0.025))
        bound = max(bound, capsule_hA(vp, k) / limit)
    res.append(("conductivity to infinity: h*A / (film+wall limit)", bound, 1.0, bound <= 1.0 + 1e-12))
    return res


if __name__ == "__main__":
    for name, val, lim, ok in unit_tests():
        print(f"{'PASS' if ok else 'FAIL'}  {val:.3e} (limit {lim:g})  {name}")
