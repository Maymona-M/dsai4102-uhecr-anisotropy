"""Clustering functions for UHECR arrival directions (Person C).
Convention: ra_rad, dec_rad are 1-D arrays in RADIANS unless a name says _deg."""
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import BallTree
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def to_unit(ra_rad, dec_rad):
    return np.c_[np.cos(dec_rad) * np.cos(ra_rad),
                 np.cos(dec_rad) * np.sin(ra_rad),
                 np.sin(dec_rad)]


# ---------- main analysis: spherical methods ----------
def sph_dbscan(ra_rad, dec_rad, eps_deg, min_pts):
    """DBSCAN with haversine (angular) distance. sklearn wants [lat, lon] = [dec, ra]."""
    X = np.c_[dec_rad, ra_rad]
    return DBSCAN(eps=np.radians(eps_deg), min_samples=min_pts,
                  metric="haversine", algorithm="ball_tree").fit_predict(X)


def sph_kmeans(ra_rad, dec_rad, k, seed=0):
    """K-means on unit vectors, centres re-normalised back onto the sphere."""
    U = to_unit(ra_rad, dec_rad)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(U)
    c = km.cluster_centers_
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    return km.labels_, c


# ---------- baselines: deliberately inappropriate on a sphere ----------
def euclid_dbscan(ra_rad, dec_rad, eps_deg, min_pts):
    """Euclidean DBSCAN on raw (RA, Dec) in degrees. Baseline only."""
    X = np.c_[np.degrees(ra_rad), np.degrees(dec_rad)]
    return DBSCAN(eps=eps_deg, min_samples=min_pts).fit_predict(X)


def plain_kmeans(ra_rad, dec_rad, k, seed=0):
    """K-means on raw (RA, Dec) in degrees. Baseline only."""
    X = np.c_[np.degrees(ra_rad), np.degrees(dec_rad)]
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


# ---------- statistics ----------
def summarise(labels):
    ids = labels[labels >= 0]
    sizes = np.bincount(ids) if len(ids) else np.array([0])
    return {"n_clusters": int((sizes > 0).sum()),
            "largest": int(sizes.max()),
            "noise": int((labels == -1).sum())}


def neighbour_counts(ra_rad, dec_rad, eps_deg):
    X = np.c_[dec_rad, ra_rad]
    tree = BallTree(X, metric="haversine")
    return tree.query_radius(X, r=np.radians(eps_deg), count_only=True) - 1

def cluster_centres(ra_rad, dec_rad, labels):
    centres = []
    for c in np.unique(labels):
        if c == -1:
            continue
        m = labels == c
        centres.append([
            np.mean(np.degrees(ra_rad[m])),
            np.mean(np.degrees(dec_rad[m]))
        ])
    return centres


def calibrate_minpts(dec_rad, eps_list=(10, 15, 20, 25, 30),
                     percentiles=(75, 90, 95), n_sky=5, seed=0):
    """minPts = chosen percentiles of the neighbour-count distribution
    pooled over simulated skies (Dec kept, RA randomised). Fixed once."""
    rng = np.random.default_rng(seed)
    table = {}
    for eps in eps_list:
        counts = np.concatenate([neighbour_counts(
            rng.uniform(0, 2 * np.pi, len(dec_rad)), dec_rad, eps)
            for _ in range(n_sky)])
        table[eps] = sorted({int(np.ceil(np.percentile(counts, p))) for p in percentiles})
    return table


def run_pipeline(ra_rad, dec_rad, minpts_table):
    out = {}
    for eps, mps in minpts_table.items():
        nc = neighbour_counts(ra_rad, dec_rad, eps)
        for mp in mps:
            labels = sph_dbscan(ra_rad, dec_rad, eps, mp)
            s = summarise(labels)
            s["max_nbrs"] = int(nc.max())
            s["centres"] = cluster_centres(ra_rad, dec_rad, labels)
            out[(eps, mp)] = s
    return out


def centre_radec_deg(c):
    """Convert unit-vector cluster centres to (RA, Dec) in degrees, for reporting."""
    ra = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(c[:, 2], -1, 1)))
    return np.c_[ra, dec]


def cluster_indices(X, labels):
    """Secondary quality indices. Noise (-1) is dropped; needs >= 2 clusters, else NaN.
    X = unit vectors for spherical methods, raw (RA, Dec) degrees for baselines."""
    m = labels >= 0
    if len(set(labels[m])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": silhouette_score(X[m], labels[m]),
            "davies_bouldin": davies_bouldin_score(X[m], labels[m]),
            "calinski_harabasz": calinski_harabasz_score(X[m], labels[m])}


def kmeans_grid(ra_rad, dec_rad, ks=(3, 4, 5, 6, 7)):
    """Run spherical K-means AND plain K-means for each k; one row per (method, k)."""
    U = to_unit(ra_rad, dec_rad)                                  # spherical feature space
    R = np.c_[np.degrees(ra_rad), np.degrees(dec_rad)]            # raw RA/Dec feature space
    rows = []
    for k in ks:
        lab_s, cen = sph_kmeans(ra_rad, dec_rad, k)               # main method
        lab_p = plain_kmeans(ra_rad, dec_rad, k)                  # deliberately wrong baseline
        for name, lab, X in (("spherical", lab_s, U), ("plain_RADec", lab_p, R)):
            row = {"method": name, "k": k,
                   "largest": int(np.bincount(lab).max()),
                   "smallest": int(np.bincount(lab).min())}
            row.update(cluster_indices(X, lab))
            if name == "spherical":
                row["centres"] = cen.tolist()
            rows.append(row)
    return pd.DataFrame(rows)