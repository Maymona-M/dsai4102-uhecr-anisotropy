# UHECR Arrival Direction Clustering Analysis
## DSAI4102 - Applied Data Mining Group Project

## Team Members

| Person | Name | Student ID | Role |
|---|---|---|---|
| A | Asma Riyaz | [Student ID] | Data preprocessing, foundation model, problem/challenges slides |
| B | Arlene Riona | [Student ID] | Exposure-aware simulations, kNN density, synthetic data |
| C | Syeda Maymona Mustafa | 60306027 | Clustering algorithms, evaluation, report methodology |
| D | Rizan | 60306369 | Significance testing, p-values, final results plots |


---

# Overview

This project studies whether Ultra-High Energy Cosmic Ray (UHECR) arrival directions contain statistically significant clustering patterns.

Since cosmic ray events are observed on a sphere, the project applies sphere-aware clustering methods and compares them against Euclidean baselines. Detected structures are validated using exposure-aware simulated skies to determine whether they are stronger than expected from random fluctuations.

The main workflow:

1. Data preprocessing and coordinate conversion
2. Exposure-aware sky simulation
3. Spherical clustering analysis
4. Statistical significance testing
5. Robustness and validation experiments

---

# Repository Structure

```
dsai4102-uhecr-anisotropy/
│
├── data/
│   └── events_clean.csv          # Cleaned UHECR events
│
├── src/
│   ├── clustering.py             # Clustering algorithms and pipeline
│   ├── plotting.py               # Sky maps and analysis figures
│   └── simulation.py             # Exposure-aware simulations
│
├── notebooks/
│   └── 02_clustering_real.ipynb  # Main clustering analysis
│
├── results/
│   └── ...                       # Generated statistics and outputs
│
├── figures/
│   └── ...                       # Generated plots
│
├── docs/
│   ├── preprocessing_notes.md
│   └── problems_log.md
│
└── README.md
```

---

# Methods

## Data Processing
- Cleaned Pierre Auger Observatory UHECR arrival direction data.
- Checked invalid values, missing data, and energy thresholds.
- Converted RA/Dec coordinates into spherical representations.

## Clustering (`src/clustering.py`)
Implemented:

- **Spherical DBSCAN**
  - Haversine angular distance
  - Tested different `eps` and `minPts` values
  - Extracted cluster sizes, noise points, and cluster centres

- **Spherical K-means**
  - Applied K-means on 3D unit vectors
  - Tested different numbers of clusters (`k=3–7`)

- **Euclidean baselines**
  - Standard DBSCAN and K-means on RA/Dec
  - Used to demonstrate why flat-space clustering is unsuitable for sky data

## Simulation (`src/simulation.py`)
Generated exposure-aware null skies by:
- Keeping the observed declination distribution
- Randomising right ascension

These simulations are used to test whether detected clusters are statistically significant.

## Visualisation (`src/plotting.py`)
Generated:
- Mollweide sky maps
- Cluster visualisations
- k-distance plots
- Baseline comparison figures
- Robustness plots

---
## Significance Testing (`src/significance.py`)
Run `run_significance.py`, then `run_robustness_detection.py`, then `make_figures_D.py`.
- Statistics: largest spherical-DBSCAN cluster at 15 (eps, minPts) settings, plus kNN density (k = 5, 10, 20).
- p = (count of simulated ≥ observed + 1) / (N + 1) over 1000 exposure-aware null skies.
- Test family m = 18, with Bonferroni and max-statistic (min-p) corrections.
- Result: no significant anisotropy (best raw p = 0.056, Bonferroni p = 1.00, family-wise p = 0.31). Detects only hotspots of roughly 80+ events
- Details, robustness and detection curve: `docs/significance_notes.md`.

---

# Current Status

| Component | Status |
|---|---|
| Data preprocessing | Complete |
| Spherical clustering | Complete |
| Visualisations | Complete |
| Exposure-aware simulations | In progress |
| Statistical significance testing | Complete  |
| Final report and slides | In progress |

---

# Reproducibility

1. Install required Python packages.
2. Run preprocessing to generate cleaned data.
3. Run simulation generation.
4. Execute clustering notebook.
5. Run significance analysis.
