"""Before/after report: old per-state Objective 1 results against the uniform pipeline.
Writes outputs/BEFORE_AFTER.md."""
import pandas as pd

import o1_config as cfg
import run as o1

HERE = o1.HERE
import sys  # noqa: E402

sys.path.insert(0, str(HERE.parent / "common_simulation"))
import run_common_validation as v1  # noqa: E402


def old_rankings(state):
    d = HERE.parent / v1.FILES[state]["d"]
    r = pd.read_csv(d / v1.FILES[state]["rank"])
    if "passes_all" in r.columns:
        r = r[r.passes_all == True]  # noqa: E712
    key = "pcm_id" if "pcm_id" in r.columns else "name"
    return r.rename(columns={key: "pcm"})


def md(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.values)


def top3_text(r, col="pcm"):
    r = r.sort_values("consensus_rank").head(3)
    return "; ".join(f"{n} ({t:.0f} °C)" for n, t in zip(r[col], r.Tm_C))


def main():
    out = ["# Objective 1: before and after the uniform pipeline (2026-12-30)", "",
           "Old = the per-state results on disk (copied to `_baseline_2026-12-30/`). "
           "New = `o1_uniform/`. PCM names are followed by melting point.", ""]
    for state in cfg.STATES:
        s = cfg.settings(state)
        base = HERE / "outputs" / state
        head = base / f"d{s['delivery_C']:.0f}"
        new = pd.read_csv(head / "rankings_full.csv")
        pool = pd.read_csv(head / "design_basis_and_pool.csv")
        old = old_rankings(state)
        out += [f"## {state.title()} (delivery {s['delivery_C']:.0f} °C)", ""]
        if state == "uttarakhand":
            out += ["Regimes changed (4 → " + str(len(pool)) + "), so old and new regimes do not pair up.", "",
                    md(pd.DataFrame([dict(old_regime=c, old_top3=top3_text(g)) for c, g in old.groupby("cluster_id")])),
                    "", md(pd.DataFrame([dict(new_regime=c, new_top3=top3_text(g, "pcm_id"))
                                         for c, g in new.groupby("cluster_id")]))]
        else:
            rows = []
            for cid, g in new.groupby("cluster_id"):
                o = old[old.cluster_id == cid]
                a = set(o.sort_values("consensus_rank").head(3).pcm)
                b = set(g.sort_values("consensus_rank").head(3).pcm_id)
                rows.append(dict(regime=cid, old_top3=top3_text(o), new_top3=top3_text(g, "pcm_id"),
                                 in_both=len(a & b)))
            out.append(md(pd.DataFrame(rows)))
        t = pool[["cluster_id", "n_points", "Tm_target_C", "Tm_target_capped_C", "L_required_kJ_per_kg",
                  "n_survivors", "kappa", "latent_floor_used", "window_widen_K"]].round(1)
        out += ["", "Design basis and candidate pool:", "", md(t), ""]
        sens = []
        for d in sorted({s["delivery_C"], *s["sensitivity_C"]}):
            r = pd.read_csv(base / f"d{d:.0f}" / "rankings_full.csv")
            for cid, g in r.groupby("cluster_id"):
                sens.append(dict(delivery_C=int(d), regime=cid, candidates=len(g), top3=top3_text(g, "pcm_id")))
        out += ["Delivery-temperature sensitivity:", "", md(pd.DataFrame(sens)), ""]
    k = pd.concat([pd.read_csv(HERE / "outputs" / st / "koppen.csv") for st in cfg.STATES]).round(3)
    out += ["## Köppen-Geiger check (report only)", "", md(k), "", "## Uttarakhand feature-set test", "",
            md(pd.read_csv(HERE / "outputs" / "uttarakhand" / "regimes" / "feature_test.csv").round(3)), ""]
    sim = HERE / "outputs" / "sim" / "summary.csv"
    if sim.exists():
        t = pd.read_csv(sim)
        t = t[~t.case.str.endswith("_sc") & (t.case != "water")]
        t = t[["state", "delivery_C", "cluster_id", "case", "pcm", "gain_vs_water_kWh", "gain_pct_demand"]].round(1)
        head = t[t.apply(lambda r: r.delivery_C == cfg.settings(r.state)["delivery_C"], axis=1)]
        out += ["## Common-plant simulation, headline delivery (unvalidated model)", "",
                "Gain = auxiliary energy saved against a water-only tank, kWh per year.", "", md(head), ""]
    (HERE / "outputs" / "BEFORE_AFTER.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
