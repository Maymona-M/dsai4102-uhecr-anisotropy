"""Person D final plots: sky map w/ candidates, null histograms, robustness heatmap, detection curve."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.plotting import sky_ax, plot_sky, _lon
from src.significance import *

DARK = len(sys.argv) > 1 and sys.argv[1] == "dark"
FG = "white" if DARK else "k"
OUT = "figures/dark" if DARK else "figures"
if DARK:
    import os
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#010000", "axes.facecolor": "#010000", "savefig.facecolor": "#010000",
                         "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white",
                         "axes.edgecolor": "#B8989E", "grid.color": "#555555", "legend.facecolor": "#010000", "legend.edgecolor": "#B8989E"})

df = pd.read_csv("events_clean.csv"); ra, dec = df.ra_rad.values, df.dec_rad.values
table = make_table(dec); names = setting_names(table)
null = np.load("results/sig_null_stats.npy"); obs = np.load("results/sig_obs_stats.npy")
mp = np.load("results/sig_minp_null.npy"); res = pd.read_csv("results/sig_pvalues.csv")
fam = json.load(open("results/sig_family.json")); rob = pd.read_csv("results/sig_robustness.csv")
det = pd.read_csv("results/sig_detection_curve.csv"); N = len(null)

# ---- D1: sky map, candidates marked (RA increases to the RIGHT, as in the other figures)
fig = plt.figure(figsize=(11, 5.5)); ax = sky_ax(fig, 111, f"Real sky (n={len(ra)}) with candidate regions")
plot_sky(ax, ra, dec, s=3)
db = rob[rob.note == "DBSCAN centre group"].head(3)
for _, r in db.iterrows():
    ax.scatter(_lon(np.radians(r.RA_deg)), np.radians(r.Dec_deg), marker="*", s=260, c="red", edgecolor="k", zorder=5)
    ax.annotate(f"{r.share_of_15_DBSCAN_settings:.0%}", (_lon(np.radians(r.RA_deg)), np.radians(r.Dec_deg)), xytext=(6, 6), textcoords="offset points", fontsize=8)
kn = rob[rob.note.str.startswith("kNN")]
ax.scatter(_lon(np.radians(kn.RA_deg.values)), np.radians(kn.Dec_deg.values), marker="D", s=50, c="orange", edgecolor="k", zorder=5, label="kNN densest event (k=5,10,20)")
for nm, r_, d_, c in (("Cen A (reported)", 201.4, -43.0, "green"), ("TA hotspot (reported)", 146.7, 43.2, "purple")):
    ax.scatter(_lon(np.radians(r_)), np.radians(d_), marker="P", s=110, c=c, edgecolor="k", zorder=6, label=nm)
ax.scatter([], [], marker="*", s=200, c="red", edgecolor="k", label="DBSCAN candidate (label = % of settings)")
ax.legend(loc="lower center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/figD1_sky_candidates.png", dpi=200); plt.close()

# ---- D2a: headline null histogram = family minimum p (max-statistic method)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].hist(-np.log10(mp), bins=30, color="steelblue", alpha=.85)
axs[0].axvline(-np.log10(fam["obs_min_p"]), c=FG, lw=2, label=f"observed (min p = {fam['obs_min_p']:.3f})")
axs[0].set(xlabel="-log10 (smallest p over the 18 settings)", ylabel="simulated skies",
           title=f"Family-wise null, N={N}: adjusted p = {fam['p_maxstat_min_p']:.3f}"); axs[0].legend()
# D2a right: strongest single setting
j = int(res.p_raw.idxmin())
axs[1].hist(null[:, j], bins=30, color="steelblue", alpha=.85)
axs[1].axvline(obs[j], c=FG, lw=2)
axs[1].set(xlabel="largest cluster size", title=f"{names[j]}: raw p = {res.p_raw[j]:.3f}, Bonferroni p = {res.p_bonf[j]:.2f}")
plt.tight_layout(); plt.savefig(f"{OUT}/figD2_null_histogram.png", dpi=200); plt.close()

# ---- D2b: all 18 settings
fig, axs = plt.subplots(3, 6, figsize=(17, 7))
for j, a in enumerate(axs.ravel()):
    a.hist(null[:, j], bins=25, color="steelblue", alpha=.85); a.axvline(obs[j], c=FG, lw=1.8)
    a.set_title(f"{names[j].replace('DBSCAN ','')}\np={res.p_raw[j]:.3f}", fontsize=8); a.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/figD2b_null_all_settings.png", dpi=170); plt.close()

# ---- D3: robustness heatmap over eps x minPts (rows = eps, cols = minPts percentile rank)
eps_l = list(table); H = np.full((len(eps_l), 3), np.nan); P = H.copy(); Z = H.copy(); i = 0
for r_, e in enumerate(eps_l):
    for c in range(3):
        P[r_, c] = res.p_raw[i]; Z[r_, c] = res.z[i]; i += 1
fig, ax = plt.subplots(figsize=(6.5, 4.6)); im = ax.imshow(-np.log10(P), cmap="viridis", aspect="auto", vmin=0)
for r_ in range(len(eps_l)):
    for c in range(3):
        ax.text(c, r_, f"p={P[r_,c]:.3f}\nz={Z[r_,c]:.1f}", ha="center", va="center", color="w", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(["minPts lowest\n(95th pct)", "middle\n(99th pct)", "highest\n(99.9th pct)"])
ax.set_yticks(range(len(eps_l))); ax.set_yticklabels([f"{e}°" for e in eps_l]); ax.set_ylabel("eps")
ax.set_title("Raw p (uncorrected) per DBSCAN setting"); plt.colorbar(im, label="-log10 p")
plt.tight_layout(); plt.savefig(f"{OUT}/figD3_robustness_heatmap.png", dpi=200); plt.close()

# ---- D4: detection rate over planted-cluster size and spread (Arlene's grid + stronger extension)
ext = pd.read_csv("results/sig_detection_extended.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, d_, ttl in ((axs[0], det, "Planted skies from the shared set"), (axs[1], ext, "Stronger plants (extension)")):
    piv = d_.pivot(index="n_cluster", columns="sigma_deg", values="detect_maxstat")
    im = ax.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.0%}", ha="center", va="center", color="w" if piv.values[i, j] < .6 else "k", fontsize=11)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{c:g}°" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    ax.set_xlabel("spread of planted cluster (sigma)"); ax.set_ylabel("events in planted cluster"); ax.set_title(ttl, fontsize=10)
fig.colorbar(im, ax=axs, label="fraction detected (family-wise p ≤ 0.05)")
plt.savefig(f"{OUT}/figD4_detection_curve.png", dpi=200, bbox_inches="tight"); plt.close()
print("figures done")
