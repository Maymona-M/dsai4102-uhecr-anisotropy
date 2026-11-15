"""Significance testing for the UHECR anisotropy project (Person D).

Statistic vector per sky (agreed interface: coordinates in, numbers out):
  * 15 x  largest DBSCAN cluster size, one per (eps, minPts) setting     [from C]
  *  3 x  kNN density  D_k = -(min over events of the k-th neighbour distance), k = 5, 10, 20  [from B]
For every statistic, LARGER = more clustered, so every test is one-sided upper tail.

simulate_sky / knn_density are imported from src/simulation.py (Person B) when it exists;
otherwise the fallbacks below (written to B's spec) are used so this file runs stand-alone.
"""
import numpy as np
from sklearn.neighbors import BallTree
from src.clustering import sph_dbscan, summarise, calibrate_minpts

try:                                            # Person B's versions win if present
    from src.simulation import simulate_sky, knn_density
    SIM_SOURCE = "src/simulation.py (Person B)"
except ImportError:
    SIM_SOURCE = "fallback in src/significance.py (written to B's spec)"

    def simulate_sky(dec_array, rng):
        """Exposure-aware null: keep every real declination, draw RA uniformly in [0, 2pi)."""
        return rng.uniform(0, 2 * np.pi, len(dec_array)), np.asarray(dec_array).copy()

    def knn_density(coords, k):
        """Angular distance (rad) to the k-th neighbour of each event. coords = (dec, ra) in rad."""
        tree = BallTree(coords, metric="haversine")
        d, _ = tree.query(coords, k=k + 1)      # column 0 is the event itself
        return d[:, k]

KS = (5, 10, 20)
EPS_LIST = (10, 15, 20, 25, 30)


def make_table(dec_rad):
    """Fixed minPts table (95/99/99.9th percentile of null neighbour counts). Declinations are
    shared by real and simulated skies, so calibrating once does not leak the real RA."""
    return calibrate_minpts(dec_rad, eps_list=EPS_LIST, percentiles=(95, 99, 99.9))


def setting_names(table):
    names = [f"DBSCAN eps={e} minPts={m}" for e, mps in table.items() for m in mps]
    return names + [f"kNN k={k}" for k in KS]


def sky_stats(ra_rad, dec_rad, table):
    """Statistic vector for one sky."""
    out = []
    for eps, mps in table.items():
        for mp in mps:
            out.append(summarise(sph_dbscan(ra_rad, dec_rad, eps, mp))["largest"])
    X = np.c_[dec_rad, ra_rad]
    for k in KS:
        out.append(-float(np.degrees(knn_density(X, k)).min()))
    return np.array(out, dtype=float)


def p_values(obs, null):
    """Per-setting one-sided Monte Carlo p = (#sim >= obs + 1) / (N + 1)  (never exactly 0)."""
    return ((null >= obs).sum(axis=0) + 1) / (len(null) + 1)


def bonferroni(p, m=None):
    m = len(p) if m is None else m
    return np.minimum(1.0, p * m)


def minp_null(null):
    """Null distribution of the smallest per-setting p across the whole family (max-statistic
    method, rank-scale so settings with different units are comparable).
    Rank of each sim among the N sims for each setting (ties share the best rank)."""
    N = null.shape[0]
    # p of sim i for setting j, comparing it with all N sims (self included)
    ps = np.empty_like(null, dtype=float)
    for j in range(null.shape[1]):
        col = null[:, j]
        srt = np.sort(col)
        ge = N - np.searchsorted(srt, col, side="left")
        ps[:, j] = ge / N
    return ps.min(axis=1)


def adjusted_p_minp(obs_p_min, minp_dist):
    """Family-wise p of an observed sky: fraction of null skies whose min-p is <= observed min-p."""
    return (np.sum(minp_dist <= obs_p_min + 1e-12) + 1) / (len(minp_dist) + 1)


def sky_minp(obs, null):
    """Observed sky's min over settings of its p value against the null sample."""
    return ((null >= obs).sum(axis=0) + 1).min() / (len(null) + 1)
