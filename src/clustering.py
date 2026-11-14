"""Clustering functions for UHECR arrival directions (Person C).

Convention: ra_rad, dec_rad are 1-D arrays in RADIANS unless a name says _deg.

Layout of this module:
  1. Main analysis   - spherical DBSCAN and spherical K-means (correct on a sphere)
  2. Baselines       - Euclidean DBSCAN / plain K-means on raw (RA, Dec), used only
                       to show what goes wrong when the sphere is ignored
  3. Statistics      - cluster summaries, neighbour counts, centres, minPts calibration
  4. Pipeline        - runs DBSCAN over a grid of (eps, minPts) values
  5. Quality indices - silhouette / Davies-Bouldin / Calinski-Harabasz and a K-means grid
"""
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import BallTree
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def to_unit(ra_rad, dec_rad):
    """Convert (RA, Dec) in radians to 3-D unit vectors on the sphere.

    Returns an array of shape (n_events, 3) with columns x, y, z.
    Working with unit vectors avoids the RA 0/360 wraparound and the pole
    distortion that raw RA/Dec coordinates have.
    """
    return np.c_[np.cos(dec_rad) * np.cos(ra_rad),
                 np.cos(dec_rad) * np.sin(ra_rad),
                 np.sin(dec_rad)]


# ---------- main analysis: spherical methods ----------
def sph_dbscan(ra_rad, dec_rad, eps_deg, min_pts):
    """DBSCAN with haversine (angular) distance. sklearn wants [lat, lon] = [dec, ra].

    eps_deg is the neighbourhood radius in degrees (converted to radians for
    sklearn); min_pts is the minimum number of points to form a dense region.
    Returns one label per event; noise points get the label -1.
    """
    X = np.c_[dec_rad, ra_rad]  # haversine expects (latitude, longitude) order
    return DBSCAN(eps=np.radians(eps_deg), min_samples=min_pts,
                  metric="haversine", algorithm="ball_tree").fit_predict(X)


def sph_kmeans(ra_rad, dec_rad, k, seed=0):
    """K-means on unit vectors, centres re-normalised back onto the sphere.

    Returns (labels, centres): labels has one cluster id per event, centres is
    a (k, 3) array of unit vectors. Every event is assigned (no noise label).
    """
    U = to_unit(ra_rad, dec_rad)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(U)
    c = km.cluster_centers_
    # K-means centres are averages and lie inside the sphere, so push them back to length 1
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    return km.labels_, c


# ---------- baselines: deliberately inappropriate on a sphere ----------
def euclid_dbscan(ra_rad, dec_rad, eps_deg, min_pts):
    """Euclidean DBSCAN on raw (RA, Dec) in degrees. Baseline only.

    Ignores spherical geometry: distances shrink in RA near the poles and
    clusters are split at the RA 0/360 edge.
    """
    X = np.c_[np.degrees(ra_rad), np.degrees(dec_rad)]
    return DBSCAN(eps=eps_deg, min_samples=min_pts).fit_predict(X)


def plain_kmeans(ra_rad, dec_rad, k, seed=0):
    """K-means on raw (RA, Dec) in degrees. Baseline only.

    Same geometric problems as euclid_dbscan. Returns labels only.
    """
    X = np.c_[np.degrees(ra_rad), np.degrees(dec_rad)]
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


# ---------- statistics ----------
def summarise(labels):
    """Summarise a labelling as {n_clusters, largest, noise}.

    n_clusters = number of real clusters (noise label -1 excluded),
    largest    = size of the biggest cluster,
    noise      = number of events labelled -1.
    """
    ids = labels[labels >= 0]  # drop noise before counting
    sizes = np.bincount(ids) if len(ids) else np.array([0])
    return {"n_clusters": int((sizes > 0).sum()),
            "largest": int(sizes.max()),
            "noise": int((labels == -1).sum())}


def neighbour_counts(ra_rad, dec_rad, eps_deg):
    """For each event, count how many OTHER events lie within eps_deg (angular).

    Uses a haversine BallTree. The "- 1" removes the event itself, which is
    always returned as its own neighbour.
    """
    X = np.c_[dec_rad, ra_rad]
    tree = BallTree(X, metric="haversine")
    return tree.query_radius(X, r=np.radians(eps_deg), count_only=True) - 1


def cluster_centres(ra_rad, dec_rad, labels):
    """Centre of each DBSCAN cluster as a unit vector (n_clusters, 3).

    Mean of member unit vectors, re-normalised onto the sphere, so it is
    correct across the RA 0/360 wraparound (unlike averaging RA in degrees).
    """
    U = to_unit(ra_rad, dec_rad)
    cs = []
    for lab in sorted(set(labels[labels >= 0])):      # skip noise (-1)
        m = U[labels == lab].mean(axis=0)
        cs.append(m / np.linalg.norm(m))
    return np.array(cs).reshape(-1, 3)                # always 2-D, even with 0 clusters


def calibrate_minpts(dec_rad, eps_list=(10, 15, 20, 25, 30),
                     percentiles=(75, 90, 95), n_sky=5, seed=0):
    """minPts = chosen percentiles of the neighbour-count distribution
    pooled over simulated skies (Dec kept, RA randomised). Fixed once.

    Idea: in a sky with no real clustering, neighbour counts show what "normal"
    density looks like. Choosing minPts from its upper percentiles means a
    point only counts as dense if it beats most of what chance produces.

    Returns {eps_deg: [minPts, ...]} (sorted, duplicates removed), which is
    the table that run_pipeline expects.
    """
    rng = np.random.default_rng(seed)
    table = {}
    for eps in eps_list:
        # pool neighbour counts from n_sky randomised skies (same Dec, random RA)
        counts = np.concatenate([neighbour_counts(
            rng.uniform(0, 2 * np.pi, len(dec_rad)), dec_rad, eps)
            for _ in range(n_sky)])
        table[eps] = sorted({int(np.ceil(np.percentile(counts, p))) for p in percentiles})
    return table


def run_pipeline(ra_rad, dec_rad, minpts_table, with_centres=False):
    """Run spherical DBSCAN for every (eps, minPts) pair in minpts_table.

    minpts_table: {eps_deg: [minPts, ...]}, e.g. from calibrate_minpts.
    Returns {(eps, minPts): summary dict} where the summary has n_clusters,
    largest, noise, max_nbrs (largest neighbour count at that eps), and
    optionally centres (list of unit vectors).

    with_centres=True only for the real data. Leave False for simulated skies.
    """
    out = {}
    for eps, mps in minpts_table.items():
        nc = neighbour_counts(ra_rad, dec_rad, eps)    # max_nbrs depends only on eps
        for mp in mps:
            labels = sph_dbscan(ra_rad, dec_rad, eps, mp)
            s = summarise(labels)
            s["max_nbrs"] = int(nc.max())
            if with_centres:
                s["centres"] = cluster_centres(ra_rad, dec_rad, labels).tolist()
            out[(eps, mp)] = s
    return out


def centre_radec_deg(c):
    """Unit-vector centres -> (RA, Dec) in degrees, for reporting and plotting.

    RA is wrapped into [0, 360). Returns an array of shape (n, 2).
    """
    c = np.asarray(c).reshape(-1, 3)
    ra = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(c[:, 2], -1, 1)))  # clip guards against rounding just past +-1
    return np.c_[ra, dec]


def cluster_indices(X, labels):
    """Secondary quality indices. Noise (-1) is dropped; needs >= 2 clusters, else NaN.

    X = unit vectors for spherical methods, raw (RA, Dec) degrees for baselines.
    Returns silhouette (higher is better), Davies-Bouldin (lower is better) and
    Calinski-Harabasz (higher is better).
    """
    m = labels >= 0  # mask out noise points
    if len(set(labels[m])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": silhouette_score(X[m], labels[m]),
            "davies_bouldin": davies_bouldin_score(X[m], labels[m]),
            "calinski_harabasz": calinski_harabasz_score(X[m], labels[m])}


def kmeans_grid(ra_rad, dec_rad, ks=(3, 4, 5, 6, 7)):
    """Run spherical K-means AND plain K-means for each k; one row per (method, k).

    Each row has the method name, k, largest/smallest cluster size and the
    quality indices from cluster_indices. Spherical rows also store their
    centres. Returns a pandas DataFrame.
    """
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
            row.update(cluster_indices(X, lab))   # each method scored in its own feature space
            if name == "spherical":
                row["centres"] = cen.tolist()
            rows.append(row)
    return pd.DataFrame(rows)