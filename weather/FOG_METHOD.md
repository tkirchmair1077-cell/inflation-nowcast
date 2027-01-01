# Alpine Weather Page — Swiss Hochnebel / Fog Module (Stage r2)

## 1. Sources & Attribution
- **Open-Meteo Forecast API** (production NWP blend + 925/850 hPa profile): https://api.open-meteo.com/v1/forecast  
  Models: MeteoSwiss ICON-CH1 & ICON-CH2, DWD ICON-D2 & ICON-EU, Météo-France AROME-HD & ARPEGE-EU, ECMWF IFS & AIFS, NCEP GFS, ItaliaMeteo ICON-2I, GeoSphere Austria NWP 1 km (Austrian domain).
- **Open-Meteo Historical Forecast API** (backtest predictors): https://historical-forecast-api.open-meteo.com/v1/forecast
- **MeteoSwiss Open Government Data (SMN)** (calibration & OOS verification observations + live nowcast):  
  - Historical & recent hourly STAC collection: https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn  
  - Live 10-min feed (`VQHA80.csv`): https://data.geo.admin.ch/ch.meteoschweiz.messwerte-aktuell/VQHA80.csv  
  - Stations used: KLO (Zürich/Kloten, 426 m — target), UEB (Uetliberg, 854 m), NAP (Napf, 1,404 m), GUT (Güttingen, 440 m), GVE (Genève, 411 m), plus live SMN stations WAE, CHZ, REH, SMA, LAE, HOE, SAE.  
  - Attribution on page: *Quelle: Bundesamt für Meteorologie und Klimatologie MeteoSchweiz* / *MeteoSwiss Open Data*.
- **GeoSphere Austria TAWES** (live Austrian stations for Lech & Kufstein): https://dataset.api.hub.geosphere.at/v1/station/current/tawes-v1-10min
- **Section 5 Polarvortex** (from PR #204 `cursor/polarvortex-dynamic-d0f2`, head `e890aa494a`): NASA Ozone Watch (MERRA-2 / GEOS FP) & NCEP GFS via `weather/data/polarvortex.json`.

## 2. Lead Time of Archived Forecasts in the Backtest
Open-Meteo's Historical Forecast API stitches the **shortest available lead time (Day-0, typically 0–24 h from each model's operational run)** into a continuous hourly archive. It does **not** preserve multi-day lead-time forecasts (days 3–5). Consequently:
- The backtest corresponds directly to **days 1–2 (`d12`)** short-range forecast skill.
- Skill on forecast days 3–5 (`d35`) is expected to be lower than the archived Day-0 numbers reported below.

## 3. Model Calibration & Parameter Origins
- **Calibration window (in-sample):** Winter 2024/25 (01 Nov 2024 – 28 Feb 2025, 120 days, 34 fog days; `n = 858` dry daytime hours 08–15 UTC at MeteoSwiss KLO).
- **Target definition (KLO):**
  - Hourly calibration target: dry hour (`obs_rr < 0.2 mm/h`, `model_pr < 0.4 mm/h`), `sun <= 5 min/h` and `RH >= 84%`.
  - Daily verification target (08–15 UTC): total `precip < 1.0 mm`, total `sun < 1.0 h`, mean `RH >= 82%`.
- **Logistic weights (`FOG_W`):** L2-regularized (`lambda = 5.0`) logistic regression fitted strictly on Winter 2024/25 with fixed physical clipping transforms (no fitted feature scaling):  
  `FOG_W = (-3.793, +0.516, +2.245, +0.596, +0.481, +2.568, -0.537)` for `[intercept, s_cl, s_rh2, s_rh925, s_inv, s_spr, wb]`.
- **Sunshine-correction parameters (`att = max(0.05, 1.0 - 1.15 * max(0.0, p - 0.15))` for `p >= 0.35`):**  
  Heuristic linear attenuation (not jointly fitted by regression), designed to map `p = 0.35..0.98` smoothly to `0.77..0.05` of raw model sunshine. Validated OOS: fog-day sunshine MAE drops from `1.88 h` (bias `+1.88 h`) to `1.02 h` (bias `+1.01 h`).
- **Precipitation-cap rules (`pr_h >= 0.4 mm/h -> p = 0.05`; `pr_h >= 0.15 mm/h -> logit - 0.7`):**  
  Domain-based dry-stratus guard (not fitted by regression), matching the calibration dry-hour filter (`model_pr < 0.4 mm/h`) so frontal precipitation clouds are not misclassified as persistent Hochnebel.

## 4. Threshold Selection (Strictly In-Sample) & Consistency
- **Day threshold (`FOG_DAY_THRESHOLD = 45%`):** Chosen **strictly in-sample** on the Winter 2024/25 production-path 2-h block evaluation (120 days, 34 fog days), where `p >= 0.45` maximizes CSI (`0.533` vs `0.500` at `0.50`, `0.471` at `0.40`, `0.487` at `0.55`). It was **not** chosen on OOS (on OOS, `0.40` is slightly higher at `0.640` vs `0.634` at `0.45`).
- **Page & JSON consistency:** `FOG_DAY_THRESHOLD = 45` is used uniformly for:
  - Daily JSON `fog.status = "hochnebel"` (`>= 45%`), `"moeglich"` (`35–44%`), `"frei"` (`< 35%`)
  - UI day badge highlight (`.fogd.hi` at `>= 45%`)
  - Block visibility `Flat Light` / `.vis-warn` (`>= 45%`; `Fog/Whiteout` / `.vis-bad` at `>= 70%`; `Mixed` at `>= 35%`).

## 5. Production-Path Backtest (Archived 4-Model Subset)

> **Blend-weight coverage (Auditor r2):** The 4-model subset (ICON-D2, ICON-CH2, ICON-EU, ECMWF IFS) covers only **~47.4 %** of the Thalwil d12 production blend weight (36.8 % in the calibration winter 2024/25, where ICON-CH2 is empty) and 57.4 % at d35. Missing from the backtest: ICON-CH1, AROME-HD, GeoSphere 1 km, AIFS, ARPEGE-EU, GFS. The metrics below are therefore evidence for the method, not a full test of the live blend.
> **Threshold note:** 45 % is the in-sample optimum at d12 only; at d35 the in-sample optimum is 50 % (CSI 0.550 vs 0.5455). No effect on the d12 OOS claim.
Tested using the **exact production aggregation & scoring path** (`agg_blocks` 2-h blocks, `Europe/Zurich` CET, Thalwil `blend_weights.json` `d12` / `d35` weights, `_fog_eval`, `dayh` 08–18 CET = 5 blocks, `_fog_sun_att`) on the **180 OOS winter days** (Nov 2025 – Feb 2026 + Nov–Dec 2026, 66 observed fog days at KLO).

> **Scope caveat (Archived 4-Model Subset):** These metrics test the exact production code path on the **4 archived core models** (`icon_d2`, `meteoswiss_icon_ch2`, `icon_eu`, `ecmwf_ifs025` as proxy for `ecmwf_ifs`). They are **not** a full 10-model live-blend backtest because `geosphere_nwp_1km` and `meteoswiss_icon_ch1 (d1+)` are not archived in Open-Meteo Historical Forecast API (as documented in `blend_weights.json`), and `meteofrance_arome_france_hd`, `ecmwf_aifs025_single`, `meteofrance_arpege_europe`, and `gfs_seamless` were not in the cached archive (Open-Meteo returned HTTP 429 daily IP limit during this fix round).

| Variant (2-h blocks, 08–18 CET, 180 OOS days, 66 fog days) | TP | FP | FN | TN | POD | FAR | CSI | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `d12` (`cl >= 65 & rh >= 85`, `>= 2/5` blocks) | 51 | 41 | 15 | 73 | 77.3% | 44.6% | **0.477** | 0.3111 (bin) / 0.2267 (frac) |
| **Prod-path `d12`, `p >= 45%` (in-sample threshold)** | 52 | 16 | 14 | 98 | 78.8% | **23.5%** | **0.634** | **0.1261** |
| Prod-path `d12`, `p >= 50%` (reference) | 48 | 15 | 18 | 99 | 72.7% | 23.8% | 0.593 | 0.1261 |
| Baseline `d35` (`cl >= 65 & rh >= 85`, `>= 2/5` blocks) | 47 | 42 | 19 | 72 | 71.2% | 47.2% | 0.435 | 0.3389 (bin) / 0.2396 (frac) |
| Prod-path `d35`, `p >= 45%` | 53 | 16 | 13 | 98 | 80.3% | 23.2% | 0.646 | 0.1265 |

- **Sunshine MAE (OOS, `d12`):** All days `1.64 h` -> `1.22 h`; Fog days `1.88 h` -> `1.02 h`.
- **Nebelobergrenze check (OOS observed fog days, `d12`):**
  - Estimated `<= 850 m` (`n=36`): Uetliberg (854 m) sunny 23/36 (64%), Napf (1,404 m) sunny 24/36 (67%).
  - Estimated `900–1,350 m` (`n=14`): UEB sunny 7/14 (50%), NAP sunny 9/14 (64%).
  - Estimated `>= 1,400 m` (`n=15`): UEB sunny 2/15 (13%), NAP sunny 2/15 (13%).

## 6. Geographic Scope & Degraded Mode
- **Thalwil:** Calibrated on Kloten (Winter 2024/25) and OOS-validated on the 4-model archived subset (`fog.calibrated = true`).
- **Lech & Kufstein:** Not backtested (`fog.calibrated = false`). Labeled on the page as *Talnebel-Schätzung, nicht gebacktestet* (badge, detail panel, tooltip, and `heuteNote`).
- **925/850 hPa profile failure (degraded mode):** If `fetch_fog_profile` fails or any of `T/RH 925/850 hPa` is missing for a block, `_fog_eval` returns `degraded = True`. Blocks record `fog_degraded: true`, daily summaries set `fog.degraded: true`, the location JSON sets `fog_profile_degraded: true`, and the UI displays *ohne 925/850 hPa* / a degraded-profile note.
