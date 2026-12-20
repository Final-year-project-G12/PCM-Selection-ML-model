"""
05_cluster_uttarakhand.py
=========================
PHASE 4 — CLIMATE REGIME CLUSTERING, UTTARAKHAND ONLY

WHY THIS EXISTS INSTEAD OF 05_cluster_regions.py
---------------------------------------------------
05_cluster_regions.py was written for the ORIGINAL v3.0 scope: combine
signature matrices from FOUR states (Rajasthan, Assam, Tamil Nadu,
Uttarakhand) and cluster across all of them together, so a discovered
regime can cross state boundaries.

You are working on Uttarakhand only right now. That cross-state comparison
isn't required for Objective 1 to stand on its own: the objective is
"cluster meteorological data and identify Top-2/Top-3 PCM candidates per
climatic regime" — nothing in the objective statement requires those
regimes to span multiple states. Clustering Uttarakhand's population points
into their own regimes still gives you exactly what you need: different
PCM recommendations for different LOCATIONS within Uttarakhand (e.g. the
high-altitude Himalayan belt around Chamoli/Pithoragarh vs. the Doon
Valley around Dehradun vs. the Terai plains around Udham Singh Nagar/
Haridwar are very plausibly different regimes — elevation alone spans
roughly 200-2000m of populated terrain here).

If you add another state's Phase 3 output later, 05_cluster_regions.py
(unchanged, already state-parameterised) is what you switch to — this
script does NOT need to be thrown away, its output format is compatible,
it's just scoped to n=1 state for now.

Still uses Gaussian Mixture (not K-Means) for the same reason as the
4-state version: climate is a continuous gradient within a state too —
the boundary between "high-hill" and "valley/plains" Uttarakhand is not a
hard line, and a point near that boundary genuinely has partial membership
in both. Soft membership probabilities are kept and are what Phase 5/6
should read for boundary points.

INPUT  : data/processed/signatures/climate_signature_uttarakhand.csv
         (04b_climate_signature.py's output, Tier1+Tier2 merged)
OUTPUT : data/processed/clustering/
           bic_selection_uttarakhand.csv
           cluster_assignments_uttarakhand.csv   <- soft membership probabilities
           cluster_profiles_uttarakhand.csv      <- population-weighted profile
                                                   per regime — feed this into
                                                   Phase 5 PCM feasibility
                                                   filtering
         data/plots/clustering/cluster_map.png

HOW TO RUN:
  python 05_cluster_uttarakhand.py
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, CLUSTER_PLOTS_DIR

SIGNATURE_FILE = PROCESSED_DIR / "signatures" / "climate_signature_uttarakhand.csv"
OUT_DIR = PROCESSED_DIR / "clustering"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K_CANDIDATES = list(range(2, 11))     # smaller state -> smaller upper bound than the 4-state script
# K selection is AUTOMATIC by default (see select_k() below): among K values whose
# silhouette lies in the accept band, each K is ranked on silhouette (higher better),
# Davies-Bouldin (lower better) and Calinski-Harabasz (higher better); the K with the
# lowest rank-sum wins, ties going to the smaller K (parsimony). BIC is reported but
# NOT used: with 45 points and 24 z-features the diag-GMM BIC falls monotonically to
# K=10 (overfitting), so it never reaches a minimum.
# On the current data this picks K=4 (best DB 0.935 and CH 28.9, silhouette 0.362
# within 0.004 of the best); K=4 is also the most seed-stable (mean pairwise ARI 0.95
# over 10 seeds vs 0.82 at K=5, 0.87 at K=3).
#
# MANUAL OVERRIDE: set K_OVERRIDE to an integer here, or run
#   python 05_cluster_uttarakhand.py --k 5
# (the command-line flag wins over K_OVERRIDE). Leave both unset for automatic selection.
K_OVERRIDE = None
SILHOUETTE_ACCEPT_LO, SILHOUETTE_ACCEPT_HI = 0.15, 0.40   # single-state band is a bit wider than
                                                            # the 4-state 0.15-0.35 (no artificial
                                                            # between-state gaps inflating it here)
RANDOM_STATE = 42


def select_k(k_table):
    """Rank-sum vote over silhouette / Davies-Bouldin / Calinski-Harabasz.

    Only K values inside the silhouette accept band are eligible (all K if none
    are). Returns (best_k, scored_table)."""
    t = k_table.dropna(subset=["silhouette", "davies_bouldin", "calinski_harabasz"]).copy()
    eligible = t[t["in_accept_band"].astype(bool)]
    if len(eligible):
        t = eligible
    t["rank_silhouette"] = t["silhouette"].rank(ascending=False, method="min")
    t["rank_davies_bouldin"] = t["davies_bouldin"].rank(ascending=True, method="min")
    t["rank_calinski_harabasz"] = t["calinski_harabasz"].rank(ascending=False, method="min")
    t["rank_sum"] = t[["rank_silhouette", "rank_davies_bouldin",
                       "rank_calinski_harabasz"]].sum(axis=1)
    t = t.sort_values(["rank_sum", "k"])
    return int(t.iloc[0]["k"]), t


def parse_args():
    ap = argparse.ArgumentParser(description="Phase 4 GMM clustering, Uttarakhand")
    ap.add_argument("--k", type=int, default=None,
                    help="Force this number of clusters (overrides automatic selection "
                         "and K_OVERRIDE).")
    return ap.parse_args()


def main():
    args = parse_args()
    print("=" * 68)
    print("  Phase 4 — Climate Regime Clustering (Gaussian Mixture) — Uttarakhand only")
    print("=" * 68)

    if not SIGNATURE_FILE.exists():
        print(f"\n  ERROR: {SIGNATURE_FILE} not found — run 04b_climate_signature.py first.")
        return

    sig = pd.read_csv(SIGNATURE_FILE)
    sig.rename(columns={sig.columns[0]: "point_id"}, inplace=True)
    z_cols = [c for c in sig.columns if c.endswith("_z")]
    print(f"\n  Points: {len(sig)}  |  Standardized signature columns: {len(z_cols)}")
    print(f"  (lat/lon are NOT among these — never cluster on geography, plan v3.0 Section 6.2)")

    X = sig[z_cols].fillna(sig[z_cols].median()).values

    k_candidates_safe = [k for k in K_CANDIDATES if k < len(X)]
    print(f"\n[1/4] BIC + silhouette + Davies-Bouldin + Calinski-Harabasz, "
          f"K={k_candidates_safe[0]}..{k_candidates_safe[-1]} ...")

    rows = []
    for k in k_candidates_safe:
        # covariance_type="diag" (diagonal) — NOT "full" — is the correct
        # choice here. A full covariance matrix requires D*(D+1)/2
        # parameters PER component; with len(z_cols) standardized signature
        # dimensions and only 45 points total, full covariance is severely
        # overdetermined, which is exactly what caused every point's
        # max_membership_prob to saturate at 1.000 in the original run
        # (soft clustering silently degenerating to hard clustering).
        # Diagonal covariance assumes feature independence after PCA and
        # needs only D parameters per component — the standard fix for
        # high-dimensional, low-sample-count GMM, and Tamil Nadu's own
        # 133-point run made the same correction for the same reason.
        gmm = GaussianMixture(n_components=k, covariance_type="diag",
                               random_state=RANDOM_STATE, n_init=5)
        labels = gmm.fit_predict(X)
        bic = gmm.bic(X)
        if len(set(labels)) > 1:
            sil = silhouette_score(X, labels)
            db = davies_bouldin_score(X, labels)
            ch = calinski_harabasz_score(X, labels)
        else:
            sil = db = ch = float("nan")
        in_band = SILHOUETTE_ACCEPT_LO <= sil <= SILHOUETTE_ACCEPT_HI if sil == sil else False
        rows.append({"k": k, "BIC": bic, "silhouette": sil,
                     "davies_bouldin": db, "calinski_harabasz": ch,
                     "in_accept_band": in_band})
        flag = "  <- in accept band" if in_band else ""
        print(f"    K={k:2d}   BIC={bic:10.1f}   silhouette={sil:.4f}   "
              f"DB={db:.3f}   CH={ch:8.1f}{flag}")

    k_table = pd.DataFrame(rows)
    k_path = OUT_DIR / "bic_selection_uttarakhand.csv"
    k_table.to_csv(k_path, index=False)
    best_bic_k = int(k_table.loc[k_table["BIC"].idxmin(), "k"])
    in_band = k_table[k_table["in_accept_band"]]
    print(f"\n  Saved: {k_path}")
    print(f"  Lowest-BIC K: {best_bic_k}")
    if len(in_band):
        print(f"  K values in the {SILHOUETTE_ACCEPT_LO}-{SILHOUETTE_ACCEPT_HI} silhouette band: "
              f"{in_band['k'].tolist()}")

    auto_k, vote = select_k(k_table)
    vote.to_csv(OUT_DIR / "k_vote_uttarakhand.csv", index=False)
    print("\n  Automatic K selection (rank-sum of silhouette / DB / CH, lower is better):")
    print(vote[["k", "rank_silhouette", "rank_davies_bouldin",
                "rank_calinski_harabasz", "rank_sum"]].to_string(index=False))
    print(f"  Saved: {OUT_DIR / 'k_vote_uttarakhand.csv'}")
    if args.k is not None:
        K_FINAL, k_source = args.k, "manual override (--k)"
    elif K_OVERRIDE is not None:
        K_FINAL, k_source = int(K_OVERRIDE), "manual override (K_OVERRIDE)"
    else:
        K_FINAL, k_source = auto_k, "automatic"
    print(f"  Automatic pick: K={auto_k}  |  Using K={K_FINAL} ({k_source})")

    # Reported comparison against K-Means, same purpose as the 4-state
    # script: answers the "why not K-Means" question with a number instead
    # of an assertion.
    print("\n[2/4] K-Means comparison (reported only, GMM remains primary) ...")
    km_rows = []
    for k in k_candidates_safe:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km_labels = km.fit_predict(X)
        km_sil = silhouette_score(X, km_labels) if len(set(km_labels)) > 1 else float("nan")
        km_rows.append({"k": k, "kmeans_silhouette": km_sil})
    km_table = pd.DataFrame(km_rows)
    km_table.to_csv(OUT_DIR / "kmeans_comparison_uttarakhand.csv", index=False)
    print(km_table.to_string(index=False))
    print(f"  Saved: {OUT_DIR / 'kmeans_comparison_uttarakhand.csv'}")

    k_final_safe = min(K_FINAL, len(X) - 1)
    print(f"\n[3/4] Final Gaussian Mixture fit at K={k_final_safe} "
          f"(covariance_type=diag — see the note above [1/4]) ...")
    gmm_final = GaussianMixture(n_components=k_final_safe, covariance_type="diag",
                                 random_state=RANDOM_STATE, n_init=10)
    hard_labels = gmm_final.fit_predict(X)
    soft_probs = gmm_final.predict_proba(X)

    assign = sig[["point_id"]].copy()
    for c in ["lat", "lon", "population"]:
        if c in sig.columns:
            assign[c] = sig[c]
    assign["cluster_id"] = hard_labels
    assign["max_membership_prob"] = soft_probs.max(axis=1)
    for k in range(k_final_safe):
        assign[f"prob_cluster{k}"] = soft_probs[:, k]

    assign_path = OUT_DIR / "cluster_assignments_uttarakhand.csv"
    assign.to_csv(assign_path, index=False)
    print(f"  Saved: {assign_path}")

    print("\n[4/4] Population-weighted cluster profiles + map ...")
    sig["cluster_id"] = hard_labels
    profile_cols = [c for c in sig.columns
                     if c not in ("point_id", "cluster_id") and not c.endswith("_z")]

    def weighted_mean(g, col):
        w = g["population"].fillna(g["population"].median()) if "population" in g.columns else None
        if w is None or w.sum() == 0:
            return g[col].mean()
        return np.average(g[col], weights=w)

    profile_rows = []
    for cid, g in sig.groupby("cluster_id"):
        row = {"cluster_id": cid, "n_points": len(g),
               "total_population_covered": g["population"].sum() if "population" in g.columns else None}
        for col in profile_cols:
            if pd.api.types.is_numeric_dtype(g[col]):
                row[col] = weighted_mean(g, col)
        profile_rows.append(row)

    profiles = pd.DataFrame(profile_rows).sort_values("cluster_id")
    profile_path = OUT_DIR / "cluster_profiles_uttarakhand.csv"
    profiles.to_csv(profile_path, index=False)
    print(f"  Saved: {profile_path}")

    fig, ax = plt.subplots(figsize=(8, 9))
    sc = ax.scatter(sig["lon"], sig["lat"], c=hard_labels, cmap="tab10", s=60,
                     alpha=0.9, edgecolors="white", linewidths=0.6)
    for cid in sorted(sig["cluster_id"].unique()):
        sub = sig[sig["cluster_id"] == cid]
        ax.annotate(f"C{cid}", (sub["lon"].mean(), sub["lat"].mean()),
                     fontsize=11, fontweight="bold", ha="center")
    ax.set_title(f"Uttarakhand Climate Regimes — GMM, K={k_final_safe}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(CLUSTER_PLOTS_DIR / "cluster_map.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {CLUSTER_PLOTS_DIR / 'cluster_map.png'}")

    print("\n" + "=" * 68)
    print("  DONE")
    for _, row in profiles.iterrows():
        ghi = row.get("GHI_daily_kWh", float("nan"))
        ta = row.get("Ta_mean", float("nan"))
        print(f"    Cluster {int(row['cluster_id'])}: {row['n_points']} points  "
              f"GHI_daily_kWh~{ghi:.2f}  Ta_mean~{ta:.1f}C  "
              f"population~{row['total_population_covered']:,.0f}"
              if row['total_population_covered'] == row['total_population_covered'] else
              f"    Cluster {int(row['cluster_id'])}: {row['n_points']} points")
    print("=" * 68)
    print("\nNext (Phase 5): build the PCM property database (40+ candidates, 42-70C "
          "band), hard-filter it against each cluster's Tm_target / L_required "
          "from cluster_profiles_uttarakhand.csv, then rank with TOPSIS + GRA "
          "(minimum viable MCDM stack) to get a Top-2/3 per cluster.")


if __name__ == "__main__":
    main()
