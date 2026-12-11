# BoE Staff Desk public page

Publish set for GitHub Pages (`inflation-nowcast/`).

- `index.html` — page (HTML + CSS + vanilla JS). Embeds a fallback copy of `data/desk.json` and, when served over HTTP, tries to fetch the JSON.
- `data/desk.json` — figures and text from the desk’s saved note. Do not invent numbers.
- `README.md` — this file.

**As of:** commentary 8 Nov 2026, 09:00 Europe/Zurich; ONS observed data refreshed 11 Dec 2026, 09:12 Europe/Zurich
**Source:** BoE Staff Desk report, 8 Nov 2026; charts generated the same day from ONS and Bank of England Decision Maker Panel data

Also publish `charts/uk_leading_indicators_2026-12-11.png` and `charts/uk_nowcast_vs_mpr_2026-12-11.png` (regenerated 11 Dec 2026; the 8 Nov chart files are removed).

Omitted: private business-survey (PMI) figures; survey-consensus figures; licensed datasets. There is no approved desk baseline. ONS releases of 12 Nov (GDP), 17 Nov (labour market), 18 Nov (CPI) and 11 Dec (October GDP) are shown as observed data; commentary, own estimates and official projections are not re-based.

Quality labels: **V** verified, **U** unverified, **(d)** derived, **own estimate** = staff judgment.

This page is a staff-style research compilation, not official central-bank staff work. Not investment advice. After editing the JSON, run `python3 ../_build/build.py` and `python3 ../_build/leak_check.py`.

No inflation nowcast-versus-actual backtest has been produced by the BoE Staff Desk; the page states this visibly. The existing charts compare a current nowcast with official Bank of England projections, which is not a backtest.
