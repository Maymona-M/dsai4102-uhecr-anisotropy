# Exposure-aware sky simulation: README

Part of the DSAI 4102 project *Anisotropy Detection in UHECR Arrival Directions (Pierre Auger Open Data)*.

## Why these simulations exist

Clustering algorithms (K-means, DBSCAN, kNN anomaly detection) always report clusters, even on random points. So finding a cluster in the real sky proves nothing by itself. We need to know **how big a cluster chance alone can produce**, given that Auger sees some parts of the sky more than others. The simulated skies give us that reference. There are two kinds:

| Set | File | What it is | Used for |
|---|---|---|---|
| **Null skies** (1000) | `null_skies_1000.npz / .csv` | Skies with **no** real structure, only the detector's exposure bias (H0) | Getting p-values: "is the real result bigger than chance?" |
| **Planted skies** (500) | `planted_skies_500.npz / .csv` | Null skies with **one fake cluster added**, so the true answer is known | Benchmarking: "can this algorithm find a cluster of this size and spread?" |

The null skies are what support the scientific conclusion. The planted skies only show which algorithms and settings are worth trusting.

## How the skies are built

Input: `events_clean.csv`, all **2,635 events (>= 32 EeV)**. Every simulated sky has the same 2,635 events as the real one.

**Null sky**
1. Declination: each event gets a new dec drawn from a **KDE** (smooth curve) fitted to the real dec values. It is fitted on sin(dec), which avoids distortion near the poles, with reflection at the south pole and at Auger's northern limit (+44.8 deg). This keeps the exposure shape (Auger sees the south much better).
2. Right ascension: drawn **uniformly 0 to 360 deg**. Exposure is almost flat in RA because the Earth rotates, so this destroys any real clustering while keeping the bias.
3. Result: a sky with the same exposure pattern as the real one and no sources.

**Planted sky**
1. Start from a fresh null sky (a separate background from the null set).
2. Replace `n_cluster` random events with points scattered around a chosen centre. The scatter is done on the sphere as a 2D Gaussian, so `sigma_deg` is the spread (it is not a hard radius; a few points fall around 2.5 x sigma away).
3. Record which events are planted (`is_planted`), so the answer is known.

## What varies between planted skies

| Parameter | Values | Meaning |
|---|---|---|
| `n_cluster` | 5, 8, 12, 20 | Number of events in the planted cluster |
| `sigma_deg` | 5, 10, 20, 30 | Angular spread in degrees (the 10-30 scale matches the proposal) |
| Centre RA | random 0-360 | Location (random per sky) |
| Centre Dec | drawn from the real dec distribution | Keeps the cluster where Auger has exposure |

All 16 (n_cluster, sigma) combinations are cycled in turn, so each appears 31-32 times. The sizes and spreads are our own choices, not measured values. They answer the question "if a source looked like this, would we find it?" Small, wide clusters (e.g. 5 events at 30 deg) are barely above background and will mostly be missed by any algorithm.

## Files

- `sky_sim.py`: the simulator (`make_null_skies`, `make_planted_skies`, `make_planted_sky`, `to_xyz`)
- `generate_skies.py`: regenerates all skies (seeds fixed: null = 42, planted = 1, so everyone gets identical skies)
- `npz_to_csv.py`: converts the `.npz` files to CSV
- `run_kmeans.py`: example of running an algorithm over the skies
- `*.npz`: skies as arrays (fast, small); `*.csv`: the same data readable in pandas
- `planted_sky_settings.csv`: the cluster size, spread and centre for each planted sky

## File layouts

**`.npz`**
```python
import numpy as np
null = np.load("null_skies_1000.npz")["skies"]      # (1000, 2635, 2): ra_deg, dec_deg
d = np.load("planted_skies_500.npz")
d["skies"]        # (500, 2635, 2): ra_deg, dec_deg
d["is_planted"]   # (500, 2635) bool, True = planted event
d["n_cluster"], d["sigma_deg"], d["center_ra"], d["center_dec"]   # one value per sky
```

**`.csv`** (long format, one row per event per sky): `sky_id, event_idx, ra_deg, dec_deg` (+ `is_planted` in the planted file). Select one sky with `df[df.sky_id == 0]`.

## Running an algorithm on top

Write one function that takes a single sky and returns a result, then loop it over the skies. Convert to unit vectors with `to_xyz` for angular-distance methods (spherical DBSCAN, K-means on the sphere).

```python
from sky_sim import to_xyz
X = to_xyz(sky[:, 0], sky[:, 1])        # (2635, 3)
```

**1. Significance (null skies).** Pick a statistic (e.g. largest DBSCAN cluster size, or silhouette score). Compute it for the **real** sky, then for each of the 1000 null skies:

```python
p = (np.sum(null_stats >= real_stat) + 1) / (len(null_stats) + 1)
```

If you try several parameter settings (eps, k, ...), apply the **Bonferroni correction** over the number of settings.

**2. Benchmark (planted skies).** Run the algorithm on each planted sky and check whether it grouped the `is_planted` events together. Report recovery **by (n_cluster, sigma_deg)**, not as one overall average, since large tight clusters are easy and small wide ones are hard. Also run it on null skies to count false alarms.

See `run_kmeans.py` for a complete working example.

## Caveats

- Good recovery on planted clusters shows sensitivity to clusters **like the ones we planted**, not that real sources look like that.
- The real-data conclusion comes from the null-sky comparison. If nothing beats the null skies, the result is "no significant clustering at the scales and sensitivity tested", not "no sources exist".
- K-means forces every event into a cluster, so "all planted events landed in one cluster" is a weak sign of detection. Density methods (DBSCAN, kNN) give a clearer detected/missed answer.
- The KDE smoothing width uses the scipy default. It can be changed with `bw_method` as a robustness check.
- Use the same seeds and the same sample (2,635 events) for both the real analysis and the simulations.
