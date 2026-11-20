"""Exposure-aware sky simulation for UHECR arrival directions.

Null sky  : keep the observed declination distribution (smoothed with a KDE),
            randomise right ascension uniformly.
Planted   : null sky + a synthetic cluster with known location/size (ground truth).

Usage
-----
    import pandas as pd
    from sky_sim import make_null_skies, make_planted_sky, save_skies

    df = pd.read_csv("events_clean.csv")
    skies = make_null_skies(df, n_sims=1000, seed=42)   # array (n_sims, N, 2): ra, dec in deg
"""
import numpy as np
from scipy.stats import gaussian_kde

# Auger's field of view ends near dec = +44.8 deg (observed max in data: 43.4)
DEC_MAX_DEG = 44.8


def to_xyz(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra),
                            np.cos(dec) * np.sin(ra),
                            np.sin(dec)])


def _fit_dec_kde(dec_deg, bw_method=None):
    """KDE in sin(dec): uniform-in-sin(dec) = uniform on the sphere, and it
    avoids distortion near the poles."""
    s = np.sin(np.radians(dec_deg))
    return gaussian_kde(s, bw_method=bw_method)


def _reflect(s, lo, hi):
    """Fold samples back into [lo, hi] (boundary correction for the KDE)."""
    for _ in range(10):
        s = np.where(s < lo, 2 * lo - s, s)
        s = np.where(s > hi, 2 * hi - s, s)
        if np.all((s >= lo) & (s <= hi)):
            break
    return np.clip(s, lo, hi)


def make_null_skies(df, n_sims=1000, seed=0, bw_method=None, dec_max_deg=DEC_MAX_DEG):
    """Return array of shape (n_sims, N, 2) with columns (ra_deg, dec_deg).

    N = len(df). Dec drawn from a KDE of the observed dec (in sin(dec)),
    RA uniform on [0, 360).
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    kde = _fit_dec_kde(df["dec_deg"].to_numpy(), bw_method)
    lo, hi = -1.0, np.sin(np.radians(dec_max_deg))
    out = np.empty((n_sims, n, 2))
    for i in range(n_sims):
        s = kde.resample(n, seed=rng).ravel()
        s = _reflect(s, lo, hi)
        out[i, :, 1] = np.degrees(np.arcsin(s))
        out[i, :, 0] = rng.uniform(0.0, 360.0, n)
    return out


def _scatter_around(center_ra, center_dec, n, sigma_deg, rng):
    """n points around a centre; angular offset follows a 2D Gaussian
    (Rayleigh-distributed separation, scale sigma_deg), done on the sphere."""
    theta = np.radians(sigma_deg) * np.sqrt(-2 * np.log(rng.uniform(1e-12, 1, n)))
    phi = rng.uniform(0, 2 * np.pi, n)
    # points around the north pole, then rotate pole -> centre
    p = np.column_stack([np.sin(theta) * np.cos(phi),
                         np.sin(theta) * np.sin(phi),
                         np.cos(theta)])
    d, a = np.radians(90 - center_dec), np.radians(center_ra)
    Ry = np.array([[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    v = p @ (Rz @ Ry).T
    ra = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    return ra, dec


def make_planted_sky(null_sky, center_ra, center_dec, n_cluster, sigma_deg, seed=0):
    """Replace n_cluster random events of a null sky with a synthetic cluster.

    Returns (sky, is_planted): sky (N, 2) as (ra, dec); is_planted bool (N,).
    Pick centres inside Auger's field of view (dec < ~+40) or the cluster is
    unrealistic (no exposure there).
    """
    rng = np.random.default_rng(seed)
    sky = null_sky.copy()
    idx = rng.choice(len(sky), n_cluster, replace=False)
    ra, dec = _scatter_around(center_ra, center_dec, n_cluster, sigma_deg, rng)
    sky[idx, 0], sky[idx, 1] = ra, dec
    flag = np.zeros(len(sky), bool)
    flag[idx] = True
    return sky, flag


def save_skies(path, skies, **extra):
    np.savez_compressed(path, skies=skies, **extra)


def make_planted_skies(df, n_sims=500, seed=1,
                       n_clusters=(5, 8, 12, 20), sigmas_deg=(5, 10, 20, 30),
                       bw_method=None):
    """Generate n_sims skies, each with ONE planted cluster.

    Cycles through every (n_cluster, sigma) combination so each is equally
    represented. Cluster centre: RA uniform, dec drawn from the real dec KDE
    (so centres sit where Auger actually has exposure).
    Uses its own null skies (different seed from make_null_skies' default).

    Returns dict: skies (n_sims,N,2), is_planted (n_sims,N) bool,
    n_cluster, sigma_deg, center_ra, center_dec (each (n_sims,)).
    """
    rng = np.random.default_rng(seed)
    base = make_null_skies(df, n_sims=n_sims, seed=seed + 10_000, bw_method=bw_method)
    kde = _fit_dec_kde(df["dec_deg"].to_numpy(), bw_method)
    lo, hi = -1.0, np.sin(np.radians(DEC_MAX_DEG))
    combos = [(n, s) for n in n_clusters for s in sigmas_deg]
    out = dict(skies=np.empty_like(base), is_planted=np.zeros(base.shape[:2], bool),
               n_cluster=np.empty(n_sims, int), sigma_deg=np.empty(n_sims),
               center_ra=np.empty(n_sims), center_dec=np.empty(n_sims))
    for i in range(n_sims):
        n, s = combos[i % len(combos)]
        cra = rng.uniform(0, 360)
        cdec = np.degrees(np.arcsin(_reflect(kde.resample(1, seed=rng).ravel(), lo, hi)[0]))
        sky, flag = make_planted_sky(base[i], cra, cdec, n, s, seed=int(rng.integers(1 << 31)))
        out["skies"][i], out["is_planted"][i] = sky, flag
        out["n_cluster"][i], out["sigma_deg"][i] = n, s
        out["center_ra"][i], out["center_dec"][i] = cra, cdec
    return out
