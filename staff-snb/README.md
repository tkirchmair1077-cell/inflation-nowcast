# SNB Staff Desk public page

Publish set for GitHub Pages (`inflation-nowcast/`).

- `index.html` — page (HTML + CSS + vanilla JS). Embeds a fallback copy of `data/desk.json` and, when served over HTTP, tries to fetch the JSON.
- `data/desk.json` — figures and text from the desk’s saved baseline note. Do not invent numbers.
- `charts/` — official BFS CPI (headline, core 1, domestic, imported y/y); the SNB December 2026 conditional inflation forecast (September 2026 vintage dashed) versus actual CPI, with 2026 Q4 shown as a partial Oct–Nov average; official weekly sight deposits; official monthly EUR/CHF and USD/CHF (SNB cube devkum); a LIK month-on-month benchmark backtest (benchmarks only; the component model is pending); and four public Swiss business-cycle charts that replace KOF on this page (SNB cube snbkosiq UVJQ and UERW; BFS INDPAU industrial production y/y unadjusted; BFS BESTA employment outlook). The first group is drawn from already-produced official series and the already-produced 12 November 2026 benchmark backtest. The INDPAU and BESTA charts were redrawn on 1 December 2026 from official BFS files retrieved that day (both retrieved 06:13 Europe/Zurich; latest INDPAU September 2026, latest BESTA 2026 Q3); the UVJQ and UERW charts show the SNB cube snbkosiq published 16 December 2026, 15:00 (latest quarter 2026 Q4). No new model is estimated. No KOF Economic Barometer values are used or shown.
- `README.md` — this file.

**As of:** data as of 23 Dec 2026 (newest official observation); commentary as of 28 Dec 2026
**Source:** SNB Staff Desk commentary, 28 December 2026

Omitted from this public page: SNB daily exchange rates computed from Bloomberg BFIX (licensed origin; official monthly FX is shown instead); market-implied SNB pricing; an unsealed LIK component-nowcast prototype; third-party FX-intervention reports; SIX official six-decimal SARON (not fetched); licensed bank, broker and private-survey datasets; survey-consensus figures; KOF Economic Barometer (licensed; replaced here by public official SNB UVJQ/UERW and BFS INDPAU/BESTA series; no KOF Economic Barometer values are used or shown). The staff baseline for 10 December is a hold at 0%. A staff LIK nowcast point is not published. Market pricing was checked internally from a licensed source; levels are not shown.

Quality labels: **V** verified, **U** unverified, **(d)** derived, **own estimate** = staff judgment (the hawk/dove score is an Einschätzung, keine Formel).

This page is a staff-style research compilation, not official Swiss National Bank staff work and not a Governing Board projection. Not investment advice. After editing the JSON, run `python3 ../_build/build.py` and `python3 ../_build/leak_check.py`.
