"""Person D, stage 4: robustness of candidates + detection curve (injection-recovery).
Needs results/sig_null_stats.npy from run_significance.py. Usage: python run_robustness_detection.py [TRIALS]"""
import sys, json, time
import numpy as np, pandas as pd
from src.significance import *
from src.clustering import sph_dbscan, to_unit

TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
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

# ---------------- 2. detection curve ----------------
def cap_points(centre, radius_deg, n, rng):
    """n points uniform on a spherical cap (uniform in cos(angular distance))."""
    cosr = np.cos(np.radians(radius_deg))
    ct = rng.uniform(cosr, 1, n); st = np.sqrt(1 - ct**2); ph = rng.uniform(0, 2*np.pi, n)
    local = np.c_[st*np.cos(ph), st*np.sin(ph), ct]
    z = centre / np.linalg.norm(centre); a = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0])
    e1 = np.cross(z, a); e1 /= np.linalg.norm(e1); e2 = np.cross(z, e1)
    v = local[:, :1]*e1 + local[:, 1:2]*e2 + local[:, 2:]*z
    return np.arctan2(v[:, 1], v[:, 0]) % (2*np.pi), np.arcsin(np.clip(v[:, 2], -1, 1))

def inject(extra, radius, centre, rng):
    """Null sky with `extra` events REPLACED by a hotspot (keeps N fixed so the null stays valid)."""
    ra_s, dec_s = simulate_sky(dec, rng)
    if extra:
        idx = rng.choice(len(ra_s), extra, replace=False)
        ra_s[idx], dec_s[idx] = cap_points(centre, radius, extra, rng)
    return ra_s, dec_s

centre = to_unit(np.array([np.radians(100.)]), np.array([np.radians(-30.)]))[0]   # well-exposed, arbitrary
rng = np.random.default_rng(2026)
rows = []; t0 = time.time()
for extra in (0, 10, 20, 40):
    for radius in ((10,) if extra == 0 else (5, 10, 15)):
        hit_ms = hit_bf = 0
        for _ in range(TRIALS):
            r_, d_ = inject(extra, radius, centre, rng)
            s = sky_stats(r_, d_, table); pmin = sky_minp(s, null)
            hit_ms += adjusted_p_minp(pmin, minp_dist) <= 0.05
            hit_bf += min(1, pmin * len(names)) <= 0.05
        rows.append({"extra_events": extra, "radius_deg": radius, "trials": TRIALS,
                     "detect_maxstat": hit_ms / TRIALS, "detect_bonferroni": hit_bf / TRIALS})
        print(rows[-1], f"{(time.time()-t0)/60:.1f} min", flush=True)
pd.DataFrame(rows).to_csv("results/sig_detection_curve.csv", index=False)
