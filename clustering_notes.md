# UHECR Arrival Direction Clustering Analysis (Person C - Maymona Mustafa)

## Goal

The aim of this work is to identify possible clusters in Ultra-High Energy Cosmic Ray (UHECR) arrival directions while correctly handling the spherical geometry of the sky.

The main objectives were:

- Apply clustering methods using spherical distances.
- Compare correct spherical approaches against deliberately incorrect Euclidean baselines.
- Test whether detected clustering is stronger than random skies.
- Evaluate robustness using different energy thresholds.

---

# Data Preparation

The dataset contains UHECR arrival directions:

- **RA (Right Ascension)** → longitude on the sky
- **Dec (Declination)** → latitude on the sky

The analysis uses radians internally:

```text
ra_rad
dec_rad
```

The sky contains approximately:

```text
2635 events
```

---

# Coordinate Representation

## Unit Sphere Conversion

For spherical K-means, RA/Dec coordinates are converted into 3D unit vectors:

\[
x = cos(dec)cos(ra)
\]

\[
y = cos(dec)sin(ra)
\]

\[
z = sin(dec)
\]

This avoids problems caused by the spherical shape of the sky.

Function:

```python
to_unit(ra_rad, dec_rad)
```

---

# Main Clustering Method: Spherical DBSCAN

## Why DBSCAN?

DBSCAN is suitable because:

- It does not require choosing the number of clusters beforehand.
- It can identify noise points.
- It detects dense regions.

Parameters:

## eps

`eps` is the angular radius around each event.

Example:

```text
eps = 20 degrees
```

means:

> Events within 20° on the sphere can be considered neighbours.

---

## minPts

`minPts` defines how many neighbours are required for a dense region.

Higher values:

- require stronger evidence for clustering
- produce fewer clusters
- classify more points as noise

Lower values:

- detect weaker structures
- may create false clusters

---

# Spherical DBSCAN Implementation

Function:

```python
sph_dbscan()
```

Uses:

```python
metric="haversine"
```

because angular separation on a sphere is required.

Input format:

```python
[declination, right ascension]
```

in radians.

The epsilon value is converted:

```python
eps_deg × π/180
```

because sklearn haversine distance expects radians.

---

# Choosing minPts

Instead of manually selecting minPts:

```python
calibrate_minpts()
```

was created.

Method:

1. Keep the real declination distribution.
2. Randomise RA values.
3. Generate simulated skies.
4. Measure neighbour counts.
5. Select percentile values.

Percentiles used:

```python
75%
90%
95%
```

The resulting table determines possible minPts values for each eps.

---

# Complete DBSCAN Pipeline

Function:

```python
run_pipeline(ra_rad, dec_rad, minpts_table)
```

Purpose:

Runs many DBSCAN configurations quickly.

For each:

- eps value
- minPts value

it records:

- number of clusters
- largest cluster size
- number of noise events
- maximum neighbour count
- cluster centres

Output:

```python
{
(eps, minPts): results
}
```

This function is also used for simulated skies.

---

# Cluster Statistics

Function:

```python
summarise()
```

Records:

## Number of clusters

How many groups DBSCAN detected.

## Largest cluster

The size of the biggest detected group.

## Noise

Events classified as:

```text
-1
```

by DBSCAN.

---

# Cluster Centres

Function:

```python
cluster_centres()
```

Calculates the average position of each DBSCAN cluster.

Output:

```text
[
 [RA degrees, Dec degrees],
 ...
]
```

These are displayed as red stars on sky maps.

---

# Secondary Evaluation Metrics

The following metrics were calculated:

```python
silhouette_score
davies_bouldin_score
calinski_harabasz_score
```

These are secondary because clustering quality metrics do not always represent physical significance on the sky.

They are used only for comparison.

---

# Baseline Methods

## 1. Euclidean DBSCAN

Function:

```python
euclid_dbscan()
```

Runs DBSCAN on:

```text
RA degrees
Dec degrees
```

using normal Euclidean distance.

This is intentionally incorrect.

Problems:

- RA wraps around at 0°/360°.
- Distance in RA changes depending on declination.
- The sky is not a flat plane.

---

## 2. Plain K-means

Function:

```python
plain_kmeans()
```

Runs K-means directly on:

```text
RA/Dec degrees
```

This is also an inappropriate baseline.

---

# K-means Analysis

Two versions were compared:

## Spherical K-means

Uses:

```python
to_unit()
```

and clusters in 3D space.

## Plain K-means

Uses:

```python
RA/Dec degrees
```

directly.

Function:

```python
kmeans_grid()
```

Tests:

```text
k = 3,4,5,6,7
```

Results include:

- largest cluster
- smallest cluster
- silhouette score
- Davies-Bouldin score
- Calinski-Harabasz score

---

# Null Sky Testing

Purpose:

Determine whether observed clustering is stronger than random chance.

Method:

1. Keep declination distribution.
2. Randomise RA.
3. Generate many simulated skies.
4. Run the same pipeline.
5. Compare real maximum neighbour counts.

The p-value:

\[
p =
\frac{\text{simulations ≥ observed}+1}
{\text{number of simulations}+1}
\]

A low p-value suggests the real sky has stronger clustering than random skies.

---

# Figures Generated

## Figure 1

Real sky vs simulated sky.

Purpose:

Shows the exposure pattern and verifies that simulations preserve it.

---

## Figure 2

k-distance plots.

Purpose:

Shows local density structure and helps understand eps selection.

---

## Figure 3

Neighbour count distribution.

Purpose:

Explains how minPts values were chosen.

---

## Figure 4

Spherical DBSCAN on real data.

Shows:

- clusters
- noise
- cluster centres

---

## Figure 5

DBSCAN on simulated skies.

Purpose:

Checks whether detected structures are also produced by random skies.

---

## Figure 6

Spherical K-means visualisation.

Tests:

```text
k = 3–7
```

---

## Figure 7

K-means evaluation:

- elbow curve
- silhouette comparison
- real vs simulated

---

## Figure 8

Baseline failure:

Spherical DBSCAN vs Euclidean DBSCAN.

Shows why flat RA/Dec distances are incorrect.

---

## Figure 9

Pole distortion demonstration.

A degree of RA represents less real sky distance near the poles.

Relationship:

\[
distance \propto cos(dec)
\]

---

## Figure 10

Main significance plot.

Compares:

- observed maximum neighbour count
- simulated null distribution

This is the strongest evidence plot.

---

# Some questions:

## Why use haversine distance?

Because UHECR arrival directions lie on a sphere.

Haversine measures true angular separation:

- correct near poles
- handles RA wraparound
- represents real sky distance

---

## Why is K-means inappropriate?

Traditional K-means assumes:

- flat Euclidean space
- meaningful averages

The sky is spherical, so averaging RA/Dec can create incorrect centres.

---

## What happens if eps doubles?

Increasing eps:

- increases neighbourhood size
- connects more points
- creates larger clusters
- reduces noise
- may cause unrelated regions to merge

Too large eps can create artificial "mega-clusters".

---

# Final Pipeline Structure

```
Load events
     |
     ↓
Convert RA/Dec to radians
     |
     ↓
Calibrate minPts using simulated skies
     |
     ↓
Run spherical DBSCAN
     |
     ↓
Compare against:
    - Euclidean DBSCAN
    - Plain K-means
    - Spherical K-means
     |
     ↓
Evaluate using:
    - cluster statistics
    - secondary indices
    - null simulations
     |
     ↓
Generate figures and robustness tests
```