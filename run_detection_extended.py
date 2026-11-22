import sys, numpy as np, pandas as pd
sys.path.insert(0, "simulateSkies")
from sky_sim import make_null_skies, make_planted_sky
from src.significance import *

PER = 30
NS = (40, 80, 160)
SIGMAS = (5, 10, 20)
df = pd.read_csv("events_clean.csv")
table = make_table(df.dec_rad.values)
names = setting_names(table)
null = np.load("results/sig_null_stats.npy")
minp_dist = np.load("results/sig_minp_null.npy")
cells = [(n, s) for n in NS for s in SIGMAS]
base = make_null_skies(df, n_sims=PER * len(cells), seed=7)
rng = np.random.default_rng(11)
rows = []
for i in range(len(base)):
    n, s = cells[i % len(cells)]
    sky, _ = make_planted_sky(base[i], rng.uniform(0, 360), rng.choice(df.dec_deg.values), n, s, seed=int(rng.integers(1 << 31)))
    st = sky_stats(np.radians(sky[:, 0]), np.radians(sky[:, 1]), table)
    pmin = sky_minp(st, null)
    rows.append({"n_cluster": n, "sigma_deg": float(s), "p_maxstat": adjusted_p_minp(pmin, minp_dist),
                 "p_bonferroni": min(1, pmin * len(names))})
    if (i + 1) % 30 == 0:
        print(i + 1, flush=True)
pl = pd.DataFrame(rows)
pl["detected_maxstat"] = pl.p_maxstat <= 0.05
pl["detected_bonferroni"] = pl.p_bonferroni <= 0.05
curve = pl.groupby(["n_cluster", "sigma_deg"]).agg(skies=("p_maxstat", "size"), detect_maxstat=("detected_maxstat", "mean"),
                                                     detect_bonferroni=("detected_bonferroni", "mean")).reset_index()
curve.to_csv("results/sig_detection_extended.csv", index=False)
print(curve.to_string())
