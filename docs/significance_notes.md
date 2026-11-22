# Stage 4 – Significance testing (Person D)

Reproduce (from the repo root, with `null_skies_1000.npz` and `planted_skies_500.npz` present):
`python run_significance.py 1000` (about 15 min) → `python run_robustness_detection.py` (about 8 min) → `python run_detection_extended.py` (about 5 min) → `python make_figures_D.py` and `python make_figures_D.py dark` (dark = slide versions in `figures/dark/`).
Code: `src/significance.py`. Null and planted skies are Arlene's (`simulateSkies/`).

## 1. Statistics and speed
- Per sky (larger = more clustered): largest spherical-DBSCAN cluster at 15 (eps, minPts) settings (eps 10–30°, minPts from C's 95/99/99.9th-percentile table); kNN density D_k = −(smallest k-th neighbour distance), k = 5, 10, 20.
- Speed: about 0.9 s per sky, so all 1,000 null skies and 500 planted skies were run, no shrinking needed.

## 2. p-values
p = (#sim ≥ observed + 1)/(N + 1), one-sided, N = 1000, smallest possible p = 0.001.

## 3. Multiple testing
- Family: m = 15 DBSCAN settings + 3 kNN k values = 18. K-means is not tested (it always returns k clusters).
- Bonferroni: p_adj = min(1, 18 p).
- Max-statistic (min-p): for each null sky take its smallest p over the 18 settings, compare the real sky's smallest p with that distribution. Less conservative because the DBSCAN settings are strongly correlated.

| Result (Arlene's null skies) | Value |
|---|---|
| Smallest raw p (DBSCAN eps=10°, minPts=60; largest cluster 147 vs null 62 ± 53) | 0.056 |
| Bonferroni (m = 18) | 1.00 |
| Min-p family-wise | 0.31 |
| DBSCAN settings with raw p < 0.05 | 0 of 15 (z from 0.8 to 1.6, all above the null) |
| kNN density (k = 5 / 10 / 20) raw p | 0.30 / 0.85 / 0.50 |

Sensitivity: my first run used a null that keeps every real declination exactly (RA uniform). That gave smallest raw p = 0.007, Bonferroni 0.126, min-p 0.070 (`results/old_exact_dec_null/`). Arlene's null redraws declinations from a smoothed density, which spreads the null more and gives the larger p-values above. Neither null gives a significant result.

## 4. Robustness and validation
- One candidate appears in at least 70% of settings: centre about (RA 168°, Dec −77°), found in 15 of 15 settings. It is the giant cluster chaining through the high-exposure band (largest cluster 650–1100 events), not a localized hotspot. All other clusters appear in 1 of 15 settings.
- kNN densest events differ for each k: (13°, −73°), (98°, −85°), (358°, −64°). No excess over the null.
- Reported hotspots: Cen A about (201°, −43°) and the Telescope Array hotspot about (147°, +43°) are marked on the sky map. No candidate is near either. Positions are approximate, check them against the papers before citing.
- Detection (family-wise p ≤ 0.05 against the 1,000 null skies):
  - Arlene's planted skies (5/8/12/20 events, sigma 5/10/20/30°, 31–32 skies per cell): 0–10% detected in every cell, at the false-positive level. The test cannot see clusters this small.
  - Extension, same planting code (30 skies per cell):

| planted events | sigma 5° | sigma 10° | sigma 20° |
|---|---|---|---|
| 40 | 27% | 27% | 7% |
| 80 | 100% | 23% | 17% |
| 160 | 100% | 93% | 43% |

So a real hotspot would have to be roughly 80+ events (3% of the sample) within a few degrees to be found. All synthetic data are labelled as such and the generating code is in `simulateSkies/` and `run_detection_extended.py`.

## 5. Interpretation
We find no statistically significant anisotropy. The smallest raw p is 0.056 and becomes 1.00 under Bonferroni and 0.31 under the max-statistic method; the kNN density shows no excess at all. The DBSCAN statistic sits slightly above the null in every setting (z about 1 to 1.6), but those settings are strongly correlated, so this is one weak, non-significant signal and not 15 independent ones. The only candidate present in all settings is the giant cluster along the high-exposure band, which null skies also produce, so it is trivial. The conclusion holds with a stricter null that keeps declinations exactly (family-wise p = 0.07). The test is insensitive to small clusters (5–20 events) and finds only compact hotspots of roughly 80 or more events, so the result is "no significant clustering at the scales and sensitivity tested", not "no sources exist". The null randomises RA completely, so large-scale RA modulations (detector downtime, seasonal effects) would look like clustering. The result would be falsified by a family-wise p below 0.05 that is stable across eps, minPts and energy cuts at one localised spot, or by recovering a hotspot at E ≥ 40 or 50 EeV.

## Open items
- Energy-cut (E ≥ 40/50 EeV) p-values not re-tested here.
- The robustness candidate positions use vector-mean centres.
- `knn_density` is in `src/significance.py` because `simulateSkies/` has no kNN function.

## Be ready to explain
- Simulated p-value: fraction of exposure-preserving random skies whose statistic is at least as extreme as the real one (+1 so never 0).
- More tests, more false positives: with 18 tests at 5%, P(at least one false positive) is about 60% if independent, hence Bonferroni or min-p.
- Histogram: the statistic across 1,000 null skies; the white line is the real sky. Here it is inside the bulk of the null.
- Real clustering would look like: observed far to the right of the null in many settings, a localized candidate stable across eps, minPts and energy cuts, and a p-value that survives correction.
