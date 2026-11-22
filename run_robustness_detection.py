"""Person D, stage 4: robustness of candidates + detection curve (injection-recovery).
Needs results/sig_null_stats.npy from run_significance.py. Usage: python run_robustness_detection.py"""
import sys, json, time
import numpy as np, pandas as pd
from src.significance import *
from src.clustering import sph_dbscan, to_unit

df = pd.read_csv("events_clean.csv"); ra, dec = df.ra_rad.values, df.dec_rad.values
table = make_table(dec); names = setting_names(table)
null = np.load("results/sig_null_stats.npy"); obs = np.load("results/sig_obs_stats.npy")
minp_dist = np.load("results/sig_minp_null.npy"); N = len(null)
U = to_unit(ra, dec)

def ang(a, b):                                    # angle (deg) between unit vectors
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
def radec(v):
    return np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(np.clip(v[2], -1, 1)))

# ---------------- 1. robustness: where do candidates appear? ----------------
# Cluster centres via the VECTOR mean (C's cluster_centres averages RA, which breaks at 0/360 deg)
cands = []                                        # (setting_idx, unit vector, size)
si = 0
for eps, mps in table.items():
    for mp in mps:
        lab = sph_dbscan(ra, dec, eps, mp)
        for c in np.unique(lab[lab >= 0]):
            v = U[lab == c].mean(0); v /= np.linalg.norm(v)
            cands.append((si, v, int((lab == c).sum())))
        si += 1
n_db = si
groups = []                                       # greedy grouping of centres within 20 deg
for s, v, size in sorted(cands, key=lambda t: -t[2]):
    for g in groups:
        if ang(v, g["v"]) < 20: g["members"].append((s, size)); break
    else:
        groups.append({"v": v, "members": [(s, size)]})
rows = []
for g in groups:
    sett = {s for s, _ in g["members"]}
    r_, d_ = radec(g["v"])
    rows.append({"RA_deg": round(r_, 1), "Dec_deg": round(d_, 1),
                 "share_of_15_DBSCAN_settings": len(sett) / n_db,
                 "n_settings": len(sett), "max_cluster_size": max(sz for _, sz in g["members"]),
                 "passes_70pct": len(sett) / n_db >= 0.70})
rob = pd.DataFrame(rows).sort_values("share_of_15_DBSCAN_settings", ascending=False)
# densest spot per k (kNN): location of the event with the smallest k-th neighbour distance
X = np.c_[dec, ra]
for k in KS:
    d = knn_density(X, k); i = int(np.argmin(d))
    rob.loc[len(rob)] = {"RA_deg": round(df.ra_deg[i], 1), "Dec_deg": round(df.dec_deg[i], 1),
                         "share_of_15_DBSCAN_settings": np.nan, "n_settings": np.nan,
                         "max_cluster_size": np.nan, "passes_70pct": np.nan}
    rob.attrs[f"knn{k}"] = float(np.degrees(d[i]))
rob["note"] = ["DBSCAN centre group"] * (len(rob) - len(KS)) + [f"kNN densest event (k={k}, d_k={rob.attrs[f'knn{k}']:.2f} deg)" for k in KS]
rob.to_csv("results/sig_robustness.csv", index=False); print(rob.to_string())

import time
d = np.load("planted_skies_500.npz")
rows = []; t0 = time.time()
for i in range(len(d["skies"])):
    sk = d["skies"][i]
    st = sky_stats(np.radians(sk[:, 0]), np.radians(sk[:, 1]), table)
    pmin = sky_minp(st, null)
    rows.append({"sky_id": i, "n_cluster": int(d["n_cluster"][i]), "sigma_deg": float(d["sigma_deg"][i]),
                 "min_p": pmin, "p_maxstat": adjusted_p_minp(pmin, minp_dist),
                 "p_bonferroni": min(1, pmin * len(names))})
    if (i + 1) % 50 == 0:
        print(i + 1, f"{(time.time()-t0)/60:.1f} min", flush=True)
pl = pd.DataFrame(rows)
pl["detected_maxstat"] = pl.p_maxstat <= 0.05
pl["detected_bonferroni"] = pl.p_bonferroni <= 0.05
pl.to_csv("results/sig_planted_per_sky.csv", index=False)
curve = pl.groupby(["n_cluster", "sigma_deg"]).agg(skies=("sky_id", "size"), detect_maxstat=("detected_maxstat", "mean"),
                                                     detect_bonferroni=("detected_bonferroni", "mean")).reset_index()
curve.to_csv("results/sig_detection_curve.csv", index=False)
print(curve.to_string())
