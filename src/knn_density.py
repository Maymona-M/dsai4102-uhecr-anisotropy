"""kNN density search on the sphere (helpers used by 03_knn_density.ipynb).

Idea
----
For every event, find the angular distance r_k to its k-th nearest neighbour.
  small r_k  -> k events packed into a tiny circle -> dense spot
  large r_k  -> sparse spot
Density = k events / area of a spherical cap of radius r_k.
We report it as an OVERDENSITY: density divided by the all-sky average N/(4*pi),
so 1.0 = average, 3.0 = three times denser than average.

Hotspot statistic of a sky = the largest overdensity of any event (= smallest r_k).
Compare real vs simulated skies exactly like the max-neighbour-count test.

All angles: ra/dec in RADIANS unless a function says degrees.
"""
import numpy as np
from scipy.spatial import cKDTree

KS = (10, 25, 50, 100, 200)      # neighbour counts (roughly the 10-30 deg scales of the DBSCAN part)


def to_unit(ra, dec):
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def _chord_to_angle(d):
    return 2 * np.arcsin(np.clip(d / 2, 0, 1))


def knn_radii(ra, dec, ks=KS):
    """Angular distance (rad) from each event to its k-th neighbour, for each k.
    Returns (dict {k: array(N)}, neighbour index matrix with column 0 = the event itself)."""
    U = to_unit(ra, dec)
    d, idx = cKDTree(U).query(U, k=max(ks) + 1)
    return {k: _chord_to_angle(d[:, k]) for k in ks}, idx


def overdensity(r, k, n):
    """k events inside a cap of radius r, relative to the all-sky mean density."""
    return 2.0 * k / (n * (1.0 - np.cos(np.maximum(r, 1e-9))))


def local_overdensity(ra, dec, k):
    """Overdensity at every event (array of N)."""
    r, _ = knn_radii(ra, dec, (k,))
    return overdensity(r[k], k, len(ra))


def max_overdensity(ra, dec, ks=KS):
    """Hotspot statistic: max overdensity over the sky, one value per k."""
    r, _ = knn_radii(ra, dec, ks)
    return np.array([overdensity(r[k], k, len(ra)).max() for k in ks])


def max_overdensity_sky(sky_deg, ks=KS):
    """Same, for a (N,2) sky array in DEGREES (columns RA, Dec), as stored in the .npz files."""
    return max_overdensity(np.radians(sky_deg[:, 0]), np.radians(sky_deg[:, 1]), ks)


def hotspot(ra, dec, k):
    """The strongest hotspot at neighbour count k.
    Returns dict: centre (ra, dec in rad), radius_deg, overdensity, members (indices)."""
    r, idx = knn_radii(ra, dec, (k,))
    od = overdensity(r[k], k, len(ra))
    i = int(od.argmax())
    return dict(i=i, ra=ra[i], dec=dec[i], radius_deg=float(np.degrees(r[k][i])),
                overdensity=float(od[i]), members=idx[i, :k + 1])


def ang_sep_deg(ra1, dec1, ra2, dec2):
    c = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def pvalue(null_stats, obs):
    """Monte-Carlo p: fraction of null skies at least as extreme as observed (+1 correction)."""
    null_stats = np.asarray(null_stats)
    return (np.sum(null_stats >= obs, axis=0) + 1) / (len(null_stats) + 1)


# ----------------------------- plotting -----------------------------
def sky_ax(fig, pos, title):
    """Mollweide axes (RA wrapped to -180..180)."""
    ax = fig.add_subplot(pos, projection="mollweide")
    ax.set_title(title, fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax


def _wrap(ra):
    return np.where(ra > np.pi, ra - 2 * np.pi, ra)


def plot_density_sky(ax, ra, dec, od, vmin=None, vmax=None, mark=None, cmap="inferno", s=6):
    """Events coloured by local overdensity. mark = (ra, dec) of a hotspot to circle."""
    sc = ax.scatter(_wrap(ra), dec, c=od, s=s, cmap=cmap, vmin=vmin, vmax=vmax)
    if mark is not None:
        ax.scatter(_wrap(np.atleast_1d(mark[0])), np.atleast_1d(mark[1]), s=160, facecolors="none",
                   edgecolors="cyan", linewidths=1.5, zorder=5)
    return sc
