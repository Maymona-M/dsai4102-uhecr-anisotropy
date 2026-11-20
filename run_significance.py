import sys, time, json
import numpy as np, pandas as pd
from src.significance import *

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
df = pd.read_csv("events_clean.csv")
ra, dec = df.ra_rad.values, df.dec_rad.values
table = make_table(dec)
names = setting_names(table)
skies = np.load("null_skies_1000.npz")["skies"][:N]
print("null skies:", skies.shape, "| settings:", len(names), flush=True)

obs = sky_stats(ra, dec, table)
null = np.empty((len(skies), len(names)))
t0 = time.time()
for i, s in enumerate(skies):
    null[i] = sky_stats(np.radians(s[:, 0]), np.radians(s[:, 1]), table)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(skies)} skies, {(time.time()-t0)/60:.1f} min", flush=True)
np.save("results/sig_null_stats.npy", null)
np.save("results/sig_obs_stats.npy", obs)

p = p_values(obs, null)
m = len(names)
res = pd.DataFrame({"setting": names, "observed": obs,
                    "null_mean": null.mean(0), "null_sd": null.std(0),
                    "null_max": null.max(0), "z": (obs - null.mean(0)) / null.std(0),
                    "p_raw": p, "p_bonf": bonferroni(p, m)})
res.to_csv("results/sig_pvalues.csv", index=False)

mp = minp_null(null)
np.save("results/sig_minp_null.npy", mp)
obs_minp = p.min()
fam = {"N_skies": len(skies), "m": m, "m_dbscan": 15, "m_knn": len(KS),
       "obs_min_p": float(obs_minp), "p_bonferroni_min": float(min(1, obs_minp * m)),
       "p_maxstat_min_p": float(adjusted_p_minp(obs_minp, mp)),
       "min_possible_p": 1 / (len(skies) + 1),
       "seconds_per_sky": (time.time() - t0) / len(skies)}
json.dump(fam, open("results/sig_family.json", "w"), indent=1)
print(res.round(4).to_string()); print(fam)
