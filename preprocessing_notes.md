# Preprocessing notes (Stage 1, Person A)

Source: Pierre Auger Collaboration (2022), Zenodo DOI 10.5281/zenodo.6759610, file `AugerApJS2022_Yr_JD_UTC_Th_Ph_RA_Dec_E_Expo.dat`.
Output: `data/events_clean.csv`, 2635 events, E >= 32 EeV, 2004-01-19 to 2020-12-30.

## Row counts per step
| Step | Rows before | Rows after | Reason |
|---|---|---|---|
| Load raw file | 2635 | 2635 | no rows failed any range, missing-value or duplicate check |
| Energy cut E >= 10 EeV | 2635 | 2635 | file already starts at 32 EeV (Auger's own selection), so the cut removes nothing |
| Add radians and unit vectors; save | 2635 | 2635 | no rows removed |

**Final event count: 2635** (E >= 40 EeV: 1387, E >= 50 EeV: 647).

## Decisions and reasons
1. **Dataset: ApJS 2022 release, not the Open Data portal.** The portal's 81,121 events are a 10% sample, mostly low energy. The ApJS file is the full Phase One sample above 32 EeV, the data Auger used for this exact question. *Needs instructor approval (FAQ: dataset changes must be agreed).*
2. **Energy cut 10 EeV (10^19 eV) kept from the proposal; removes 0 events** because the file starts at 32 EeV. Flags `e_ge_40`, `e_ge_50` allow stricter thresholds for robustness checks.
3. **No rows removed.** No missing values, duplicates or out-of-range values.
4. **`UTC` used as the event ID**, since the file has no ID column; it is unique (smallest gap 104 s).
5. **`Yr`/`JD` kept unchanged**: they are the date of UTC − 12 h (astronomical day). All 2,635 match under that rule.
6. **RA/Dec used for the analysis; Th/Ph kept for checks only.** Recomputing zenith from RA/Dec and time reproduces `Th` to a median 0.09°. Azimuth is measured from East towards North.
7. **Radians stored as `dec_rad`, `ra_rad`**: haversine in scikit-learn needs [lat, lon] = [Dec, RA] order.
8. **Unit vectors stored** for wrap-free, distortion-free angles.

## Data quality issues found
- No event-ID column (resolved: UTC).
- `Yr`/`JD` convention undocumented; 3 events looked wrong on first pass (resolved: noon-to-noon day).
- Azimuth convention undocumented (resolved: from East, counter-clockwise).
- Sky coverage stops near Dec +45°, and density follows the detector's exposure. Not an error, but the main confounder for Stages 2–4.

## Hand-over notes
- Person B: observed declinations track the geometric exposure (max CDF gap 0.029, formally p = 0.02), supporting "keep Dec, shuffle RA" over the ideal formula.
- Person C: mean neighbour count is 30 at 10° and 261 at 30°; minPts of 5–20 would merge the whole sky. Use minPts that grows with eps, near the 90th–99th percentile (notebook Section 9).
- Person D: pair excess vs a uniform sky ≈ 32%; vs the dec-preserving sky ≈ 0.7% (z up to 3.3, 100 mocks, uncorrected). The residual is what Stage 4 tests.
