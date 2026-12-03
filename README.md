# Anisotropy Detection in UHECR Arrival Directions Using Spherical Data Mining Methods
DSAI 4102 – Applied Data Mining, Fall 2026, University of Doha for Science and Technology

## Team

| Person | Name | Student ID | Responsibility |
|---|---|---|---|
| A | Asma Riyaz | 60305750 | Data preprocessing and EDA, foundation-model check |
| B | Arlene Riona Devasahayarajan | 60304739 | Exposure-aware null and planted skies, kNN density |
| C | Syeda Maymona Mustafa | 60306027 | Spherical clustering, baselines, evaluation |
| D | Rizan Arshad Mohammed | 60306369 | Significance testing, robustness, final plots |

## Summary

We test whether the arrival directions of 2,635 ultra-high-energy cosmic rays (E ≥ 32 EeV, Pierre Auger Observatory, 2004–2020) contain clustering beyond what the detector's uneven sky coverage produces. Spherical DBSCAN, spherical K-means and kNN angular density are compared against 1,000 exposure-aware simulated skies.

**Result:** no significant clustering at 10°–30° scales. Across 18 tests the best raw p-value is 0.056 (Bonferroni 1.00, family-wise 0.31). Injection tests show a hotspot needs about 80 events within ~5° to be detected.

## Data

Raw data are not stored in this repository. Download them from the Pierre Auger Collaboration's Zenodo record:
https://doi.org/10.5281/zenodo.6759610

Place `AugerApJS2022_Yr_JD_UTC_Th_Ph_RA_Dec_E_Expo.dat` and `time_exposure.dat` in the repository root.

`events_clean.csv` (the cleaned output of `01_EDA_Pierre_Auger.ipynb`) is included, so the later steps can be run without the raw files.

## Repository structure

```
├── 01_EDA_Pierre_Auger.ipynb      # loading, quality checks, EDA → events_clean.csv
├── 02_clustering_real.ipynb       # spherical DBSCAN, spherical K-means, flat baselines
├── 03_knn_density.ipynb           # kNN angular density, energy thresholds
├── 04_foundation_model_A.ipynb    # TabPFN density cross-check (exploratory, not in report)
├── run_significance.py            # Monte Carlo p-values, 18-test family
├── run_robustness_detection.py    # robustness across settings, detection on planted skies
├── run_detection_extended.py      # detection for 40/80/160-event hotspots
├── make_figures_D.py              # significance and robustness figures
├── events_clean.csv               # cleaned dataset (2,635 events)
├── null_skies_1000.npz            # 1,000 exposure-aware null skies
├── planted_skies_500.npz          # 500 skies with injected hotspots
├── simulateSkies/                 # sky simulator and generator (see its README)
├── src/                           # clustering, kNN density, significance, plotting
├── results/                       # CSV/JSON/NPY outputs
│   └── old_exact_dec_null/        # results under the earlier exact-declination null
├── figures/                       # all figures 
├── docs/significance_notes.md     # significance and robustness details
├── preprocessing_notes.md         # every preprocessing decision
├── clustering_notes.md            # clustering decisions and parameter choices
└── requirements.txt
```

## How to reproduce

```bash
pip install -r requirements.txt
```

Run from the repository root, in this order:

1. `01_EDA_Pierre_Auger.ipynb` → `events_clean.csv` (skip if using the included file)
2. `python simulateSkies/generate_skies.py events_clean.csv` → `null_skies_1000.npz`, `planted_skies_500.npz` (fixed seeds: null = 42, planted = 1)
3. `02_clustering_real.ipynb`
4. `03_knn_density.ipynb`
5. `python run_significance.py`
6. `python run_robustness_detection.py`
7. `python run_detection_extended.py`
8. `python make_figures_D.py`

`04_foundation_model_A.ipynb` is optional and needs a TabPFN API key (entered at runtime, never saved).

## Method notes

- **Null model:** declinations drawn from a KDE of the observed sin(dec) distribution, RA uniform on [0°, 360°). Keeps the detector's coverage, removes any real structure.
- **minPts calibration:** set from the 95th, 99th and 99.9th percentiles of neighbour counts on simulated skies, so DBSCAN does not chain across the high-exposure band.
- **p-values:** p = (1 + #{null ≥ observed}) / (N + 1), with Bonferroni and max-statistic corrections over 18 tests.

Full details are in the report and in the notes files above.

## Citation

Data: The Pierre Auger Collaboration, *Astrophys. J.* 935, 170 (2022), doi:10.3847/1538-4357/ac7d4e; data doi:10.5281/zenodo.6759610.