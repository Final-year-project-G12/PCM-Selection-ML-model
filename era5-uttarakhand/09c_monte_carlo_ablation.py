"""One-noise-source-at-a-time check of 09b (Uttarakhand).

Run: python 09c_monte_carlo_ablation.py
Writes data/processed/pcm/monte_carlo_ablation.csv (1,000 draws, seed 42).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_DRAWS = 1000


def load_09b():
    spec = importlib.util.spec_from_file_location("mc", HERE / "09b_monte_carlo_stability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Rng:
    """Seeded generator; keeps the nominal weights unless they are the source."""
    def __init__(self, perturb_weights):
        self.g = np.random.default_rng(42)
        self.perturb_weights = perturb_weights

    def normal(self, loc, scale, size=None):
        return self.g.normal(loc, scale, size=size)

    def dirichlet(self, alpha):
        return self.g.dirichlet(alpha) if self.perturb_weights else alpha / alpha.sum()


def main():
    rows = []
    for source in ["weights", "melting_point", "latent_density_conductivity", "cycling"]:
        m = load_09b()
        m.NOISE_TM_K = 1.0 if source == "melting_point" else 0.0
        m.NOISE_REL_FRAC = 0.05 if source == "latent_density_conductivity" else 0.0
        m.NOISE_CYCLES_ABS = 0.10 if source == "cycling" else 0.0
        survivors = pd.read_csv(m.SURVIVORS_FILE)
        for cid, grp in survivors.groupby("cluster_id"):
            out = m.run_cluster(cid, grp[grp["passes_all"]], N_DRAWS, Rng(source == "weights"))
            out.insert(1, "noise_source", source)
            rows.append(out)
    path = m.OUT_FILE.with_name("monte_carlo_ablation.csv")
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    print("saved", path)


if __name__ == "__main__":
    main()
