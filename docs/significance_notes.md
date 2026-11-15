# Stage 4 – Significance testing (Person D)

Reproduce: `python run_significance.py 1000` (≈15 min, 1 core) → `python run_robustness_detection.py 20` (≈3 min) → `python make_figures_D.py`.
Code: `src/significance.py`. Null skies use `simulate_sky` / `knn_density` from `src/simulation.py` (Person B) if present; otherwise the fallbacks in `significance.py`, written to B's spec (Dec kept, RA ~ U[0,2π), `default_rng(42)`). **Swap in B's files and re-run before the final report.**

## 1. Statistics and speed
- Test statistics per sky (larger = more clustered): largest spherical-DBSCAN cluster at each of 15 (eps, minPts) settings (eps 10–30°, minPts fixed from C's 95/99/99.9th-percentile table); kNN density D_k = −(min k-th neighbour distance), k = 5, 10, 20.
- Speed: 0.87 s per sky → N = **1000** skies, no shrinking needed. Real sky and 1000 nulls use the same minPts table (calibrated on Dec only, so no leakage).

## 2. p-values
p = (#sim ≥ observed + 1)/(N + 1); smallest possible p = 0.001. One-sided, upper tail.

## 3. Multiple testing
- Family: m = 15 DBSCAN settings + 3 kNN k values = **18**. K-means is not tested (it always returns k clusters; indices stay secondary).
- Bonferroni: p_adj = min(1, 18·p).
- Stricter/less conservative alternative (also reported): max-statistic (min-p) method – for every null sky take the smallest per-setting p across all 18 settings, compare the real sky's smallest p with that distribution. Used because the 15 DBSCAN settings are strongly correlated, so Bonferroni over-corrects.

| Result | Value |
|---|---|
| Smallest raw p (DBSCAN eps=30°, minPts=384; largest cluster 1124 vs null 967±63, z=2.5) | 0.007 |
| Bonferroni (m=18) | **0.126** |
| Min-p family-wise | **0.070** |
| DBSCAN settings with raw p<0.05 | 8 of 15 (all 15 have z>0; z from 0.8 to 2.5) |
| kNN density (k=5/10/20) raw p | 0.31 / 0.86 / 0.45 |

## 4. Robustness and validation
- Candidate appearing in ≥70% of settings: one – centre ≈ (RA 168°, Dec −77°), found in 15/15 settings. It is the centre of the single giant cluster that chains through the high-exposure band (largest cluster 650–1100 events), i.e. an exposure/chaining effect, not a localized hotspot. Every other cluster appears in 1/15 settings (7%).
- kNN densest events: (13°, −73°), (98°, −85°), (358°, −64°) for k = 5/10/20 – different place each k, no excess over null.
- Previously reported hotspots (positions from memory – verify against the papers before citing): Cen A region ≈ (201°, −43°) and the Telescope Array hotspot ≈ (147°, +43°) are marked on the sky map. No candidate lies near either. I did not run a separate local test at these positions (would be a post-hoc extra test).
- Detection curve (injection: hotspot events *replace* random events so N stays 2635; centre RA 100°, Dec −30°; 20 injected skies per point; detection = family-wise p ≤ 0.05, min-p method):

| planted events | 5° | 10° | 15° |
|---|---|---|---|
| 0 (false-positive check) | – | 0% | – |
| 10 | 10% | 0% | 5% |
| 20 | 45% | 5% | 5% |
| 40 | 100% | 25% | 5% |

With 20 trials per point, ±~10 percentage points of noise.

## 5. Interpretation (draft paragraph)
After correcting for the 18 tests, we find no statistically significant anisotropy: the smallest raw p-value (0.007) becomes 0.13 under Bonferroni and 0.07 under the max-statistic method, and the kNN density statistic shows no excess at all. The DBSCAN largest-cluster statistic is mildly above the null at every setting (z ≈ 1–2.5), which fits the small residual pair excess (~0.7%) seen against the exposure-preserving sky, but these settings are strongly correlated, so they are one weak signal, not 15 independent ones. The only "candidate" present in all settings is the giant cluster chaining through the exposure band, i.e. it is trivial: it appears equally on simulated skies. Chance is the default explanation. The test is also limited: it reliably detects only a compact excess (≈40 extra events within 5°, ~1.5% of the sample) and misses diffuse ones (40 events within 15° detected in ~5%), so any real hotspot must be at least that strong and compact. The null randomises RA completely, so large-scale RA modulations (detector downtime, seasonal effects, a dipole) would show up as "clustering"; that is the main caveat. The result would be falsified (i.e. anisotropy established) by a family-wise p < 0.05 that is stable across settings and not reproduced on exposure-aware simulated skies, or by recovery of a localized excess that also appears in an independent energy cut (E ≥ 40/50 EeV).

## Caveats / open items
- Run with the fallback null (see top); re-run when B's `simulation.py` is merged (same seed → same results if B's null matches the spec).
- Verified against the latest `src/clustering.py` (C's fixed `cluster_centres`, vector-mean): the observed statistics and the first simulated sky reproduce the saved results exactly.
- Energy-cut robustness (E ≥ 40/50 EeV) not re-tested for p-values here.

## Be ready to explain
- Simulated p-value: fraction of exposure-preserving random skies whose statistic is at least as extreme as the real one (+1 so never 0).
- More tests → more chances that at least one looks extreme by luck: with 18 tests at 5%, P(≥1 false positive) ≈ 60% if independent, hence Bonferroni / min-p.
- Histogram: statistic across 1000 null skies; the black line is the real sky – here it sits in the upper tail but not beyond what the best of 18 tries produces by chance.
- Real clustering would look like: observed far to the right of the null in many settings, a localized candidate stable across eps/minPts and energy cuts, and an excess that survives the correction.
