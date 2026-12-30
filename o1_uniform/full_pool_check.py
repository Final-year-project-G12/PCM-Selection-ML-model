"""Full-pool checks of the headline ranking, for the paper's simulation and discussion sections.

1. Simulate every screened candidate (not only the Top-3) on the common plant of simulate.py.
2. Spearman of consensus rank against auxiliary energy, and regret of each selection rule.
3. Top-3 when the literature priors are used alone (no entropy weights).

Reads o1_uniform/outputs/<state>/d<headline>/. Writes only to o1_uniform/outputs/sim_full/.

    python full_pool_check.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import o1_config as cfg
import run as o1
import simulate as sim

s2, run_v2, sc = sim.s2, sim.run_v2, sim.sc
OUT = sim.HERE / "outputs" / "sim_full"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table, shape = sim.pcm_table(), sc.bimodal_draw_fractions()
    m = o1.load_library()
    o1.use_common_criteria(m)
    db, rich = o1.database(m)
    stats, priors, max_resid = [], [], 0.0
    for state in cfg.STATES:
        s = cfg.settings(state)
        delivery = s["delivery_C"]
        p = o1.points(state)
        full = pd.read_csv(sim.HERE / "outputs" / state / f"d{delivery:.0f}" / "rankings_full.csv")
        design = dict(V_L=100.0, Ac=2.0, Tdel=delivery, mass_kg=s["pcm_mass_kg"])
        draw = shape * s["daily_draw_L"]
        prof = o1.design_basis(p, s)
        for pr in prof.itertuples():
            cid = pr.cluster_id
            g = full[full.cluster_id == cid].reset_index(drop=True)

            # priors alone
            pool, _ = o1.feasible(db, pr, s)
            cand = pool.merge(rich, on=["pcm_id", "family"], how="left")
            w = m.reweight_corrosion_for_cluster(m.LITERATURE_WEIGHTS_TABLE13, pr.HSI_sunrise,
                                                 prof.HSI_sunrise.min(), prof.HSI_sunrise.max())
            borda, _, _ = m.run_pipeline_once(cand, w, pr.Tm_target_capped_C, pr.L_required_kJ_per_kg)
            order = borda.rank(ascending=False, method="min").sort_values()
            priors.append(dict(state=state, cluster_id=cid, top3="; ".join(order.index[:3])))

            # every candidate on the common plant
            P = np.array([s2.params(design, sim.props(table, r.pcm_id, r.Tm_C, r.latent_heat_kJ_kg))
                          for r in g.itertuples()] + [s2.params(design, None)])
            D = np.tile(draw, (len(P), 1))
            aux, dem = [], []
            for point in sim.medoid_and_others(p, state, cid):
                for year in run_v2.YEARS:
                    weather = sim.load_year(state, point, year)
                    if weather is None:
                        continue
                    res = s2.run_batch(*weather, D, P)
                    aux.append(res[:, s2.O_AUX] / 3.6e6)
                    dem.append(res[:, s2.O_DEM] / 3.6e6)
                    max_resid = max(max_resid, float(np.abs(res[:, s2.O_RESID]).max()))
            mean_aux = np.mean(aux, axis=0)
            g["aux_kWh"], water = mean_aux[:-1], float(mean_aux[-1])
            best = g.aux_kWh.min()
            fit = m.gaussian_tm_fitness(g.Tm_C.values, pr.Tm_target_capped_C)

            def regret(mask):
                return float(g.aux_kWh[mask].mean() - best)

            row = dict(state=state, cluster_id=cid, candidates=len(g),
                       spearman_rank_vs_aux=spearmanr(g.consensus_rank, g.aux_kWh)[0],
                       p_value=spearmanr(g.consensus_rank, g.aux_kWh)[1],
                       TOPSIS=regret(g.TOPSIS_rank == g.TOPSIS_rank.min()),
                       GRA=regret(g.GRA_rank == g.GRA_rank.min()),
                       PROMETHEE_II=regret(g.PROMETHEE_II_rank == g.PROMETHEE_II_rank.min()),
                       VIKOR=regret(g.VIKOR_rank == g.VIKOR_rank.min()),
                       Borda=regret(g.consensus_rank == g.consensus_rank.min()),
                       Tm_only=regret(np.isclose(fit, fit.max())),
                       Latent_only=regret(g.latent_heat_kJ_kg == g.latent_heat_kJ_kg.max()),
                       Random=float(g.aux_kWh.mean() - best),
                       best_pcm=g.pcm_id[g.aux_kWh.idxmin()], best_gain_kWh=water - best,
                       delta_1pct_demand_kWh=float(0.01 * np.mean(dem, axis=0)[0]))
            stats.append(row)
            print(state, cid, "done", flush=True)
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "regime_stats.csv", index=False)
    pd.DataFrame(priors).to_csv(OUT / "priors_only_top3.csv", index=False)
    methods = ["TOPSIS", "GRA", "PROMETHEE_II", "VIKOR", "Borda", "Tm_only", "Latent_only", "Random"]
    st.groupby("state", sort=False)[methods].mean().to_csv(OUT / "method_regret_by_state.csv")
    pd.set_option("display.width", 250)
    print(st.round(2).to_string(index=False))
    print(st.groupby("state", sort=False)[methods].mean().round(1).to_string())
    print(pd.DataFrame(priors).to_string(index=False))
    print("max energy residual", max_resid)


if __name__ == "__main__":
    main()
