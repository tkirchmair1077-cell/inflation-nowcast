# Extended-range forecast archive

Daily snapshots of Open-Meteo hourly forecasts for the four fixed weather-page
locations (Lech, Kufstein, Thalwil, Porto Cervo / Liscia Ruja) and the five
extended-range models used by the page's day-7 / day-14 blocks:

- `ecmwf_aifs025_single`
- `ecmwf_ifs025`
- `gfs_seamless`
- `icon_global`
- `gem_global`

Each file `YYYY-MM-DD.json.gz` is one UTC run date. Rows carry init date,
model, location, lead day, and hourly `temperature_2m`, `precipitation`,
`snowfall`, and `wind_speed_10m`.

A same-day re-run never replaces an existing file with fewer non-empty rows.
The snapshot with more usable hourly values is kept. A partial file is stored
only when that day has no file yet, or when the new file is at least as
complete as the committed one.

`icon_global` is empty from about lead day 9, and `gem_global` is empty from
about lead day 12. That is expected: those models do not cover the full
16-day request range.

These snapshots exist because the Open-Meteo Previous Runs API only reaches
`previous_day7`. After about three months they can be used to backtest the
weather page's Day-14 model weights.

This folder lives on the `weather-archive` branch only. It is not published
with GitHub Pages.

## Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/).

Open-Meteo API data are licensed under
[Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You must give appropriate credit, provide a link to the licence, and indicate
if changes were made.

Suggested credit:

```
Weather data by Open-Meteo.com (https://open-meteo.com/), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
```

Citation:

Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
https://doi.org/10.5281/ZENODO.7970649
