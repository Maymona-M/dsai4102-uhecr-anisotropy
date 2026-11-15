"""Person D: run the full significance analysis. Usage: python run_significance.py [N_SKIES]
Writes results/sig_*.csv|npy and (via make_figures) figures/figD_*.png"""
import sys, time, json
import numpy as np, pandas as pd
from src.significance import *

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
df = pd.read_csv("events_clean.csv")
ra, dec = df.ra_rad.values, df.dec_rad.values
table = make_table(dec)
names = setting_names(table)
print("source of simulate_sky:", SIM_SOURCE, "| settings:", len(names), flush=True)

t = time.time(); obs = sky_stats(ra, dec, table); t_one = time.time() - t
print(f"1 sky = {t_one:.2f}s  -> {N} skies ~ {t_one*N/60:.1f} min", flush=True)

rng = np.random.default_rng(42)                      # seeded as in B's spec
null = np.empty((N, len(names)))
t0 = time.time()
for i in range(N):
    ra_s, dec_s = simulate_sky(dec, rng)
    null[i] = sky_stats(ra_s, dec_s, table)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{N} skies, {(time.time()-t0)/60:.1f} min", flush=True)
np.save("results/sig_null_stats.npy", null)
np.save("results/sig_obs_stats.npy", obs)

p = p_values(obs, null)
m_db = sum(len(v) for v in table.items() for v in [v[1]])
m = len(names)
res = pd.DataFrame({"setting": names, "observed": obs,
                    "null_mean": null.mean(0), "null_sd": null.std(0),
                    "null_max": null.max(0), "z": (obs - null.mean(0)) / null.std(0),
                    "p_raw": p, "p_bonf": bonferroni(p, m)})
res.to_csv("results/sig_pvalues.csv", index=False)

mp = minp_null(null)
np.save("results/sig_minp_null.npy", mp)
obs_minp = p.min()
fam = {"N_skies": N, "m": m, "m_dbscan": 15, "m_knn": len(KS),
       "obs_min_p": float(obs_minp), "p_bonferroni_min": float(min(1, obs_minp * m)),
       "p_maxstat_min_p": float(adjusted_p_minp(obs_minp, mp)),
       "min_possible_p": 1 / (N + 1), "seconds_per_sky": t_one}
json.dump(fam, open("results/sig_family.json", "w"), indent=1)
print(res.round(4).to_string()); print(fam)
