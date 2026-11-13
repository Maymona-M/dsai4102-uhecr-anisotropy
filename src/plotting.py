"""Plot helpers for the UHECR clustering project (Person C).
All angles in: radians for ra_rad/dec_rad. Sky maps use a Mollweide projection."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from src.clustering import centre_radec_deg


def _lon(ra_rad):
    # Mollweide wants longitude in [-pi, pi]; RA is in [0, 2pi], so shift the upper half.
    # (RA increases to the RIGHT on these maps; astronomers often flip it. Say so in captions.)
    return np.where(ra_rad > np.pi, ra_rad - 2 * np.pi, ra_rad)


def sky_ax(fig, pos, title=""):
    """Create an all-sky (Mollweide) axis. pos like 121 = 1 row, 2 cols, 1st panel."""
    ax = fig.add_subplot(pos, projection="mollweide")
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=10)
    return ax


def plot_sky(ax, ra_rad, dec_rad, labels=None, centres=None, s=4):
    """Scatter events on the sky.
    labels=None   -> all events one colour (raw data map)
    labels given  -> noise (-1) in light grey, each cluster its own colour
    centres       -> cluster centres (unit vectors or RA/Dec degrees), drawn as red stars
    lon = _lon(ra_rad)
    if labels is None:
        ax.scatter(lon, dec_rad, s=s, c="steelblue", alpha=0.6)
    else:
        noise = labels == -1
        ax.scatter(lon[noise], dec_rad[noise], s=s, c="lightgrey", label="noise")
        cmap = plt.cm.tab10
        for i, lab in enumerate(sorted(set(labels[~noise]))):
            m = labels == lab
            ax.scatter(lon[m], dec_rad[m], s=s, color=cmap(i % 10), label=f"cluster {lab}")
    if centres is not None:
        centres = np.array(centres)
        # K-means centres: unit vectors (x,y,z)
        if centres.shape[1] == 3:
            c = np.radians(centre_radec_deg(centres))
        # DBSCAN centres: already [RA deg, Dec deg]
        else:
            c = np.radians(centres)
        ax.scatter(_lon(c[:, 0]), c[:, 1], marker="*", s=200, c="red", edgecolor="k", zorder=5)


def k_distance(ra_rad, dec_rad, k):
    """Sorted angular distance (degrees) from each event to its k-th nearest neighbour.
    Same idea as the tutorial's k-distance graph, but with haversine distance."""
    X = np.c_[dec_rad, ra_rad]
    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine").fit(X)  # +1: point itself is its own neighbour
    d, _ = nn.kneighbors(X)
    return np.sort(np.degrees(d[:, k]))