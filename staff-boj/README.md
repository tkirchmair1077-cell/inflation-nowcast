# BoJ Staff Desk public page

Publish set for GitHub Pages (`inflation-nowcast/`).

- `index.html` — page (HTML + CSS + vanilla JS). Embeds a fallback copy of `data/desk.json` and, when served over HTTP, tries to fetch the JSON.
- `data/desk.json` — figures and text from the desk's saved note. Do not invent numbers.
- `README.md` — this file.

**As of:** 29 Dec 2026 for the Labour Force Survey and jobs-to-applicants ratio, November 2026 (both released 25 Dec 2026); 25 Dec 2026 for Tokyo ku-area CPI December 2026 (preliminary, released 25 Dec 2026); commentary updated 28 Dec 2026 for the BoJ Summary of Opinions at the 17–18 Dec 2026 meeting (released 28 Dec 2026); 24 Dec 2026 for SPPI November 2026 (preliminary, released 24 Dec 2026); other series as of 22 Dec 2026 (update of the refresh of 21 Dec 2026, on the refresh of 15 Dec 2026 on the refresh of 11 Dec and the first run of 1 Nov 2026)
**Commentary:** 28 Dec 2026 (BoJ Summary of Opinions at the 17–18 Dec 2026 meeting, released 28 Dec 2026, added; Tokyo ku-area CPI December 2026 kept; Governor Ueda's Keidanren speech of 24 Dec 2026 and SPPI November 2026 kept; October-minutes comment of 23 Dec 2026 kept; January call probabilities unchanged)
**Source:** BoJ Staff Desk update of 29 Dec 2026; official outturns from the Statistics Bureau of Japan, Cabinet Office (ESRI), MHLW and the Bank of Japan.

Language: English.

Omitted: private forecast surveys, PMI flash, OIS or market probabilities from secondary sources (kept internal), licensed datasets.
The 1 Nov nowcasts are kept only for comparison with outturns. No new nowcast was issued in this refresh.

Quality labels: **V** verified in a primary source, **U** unverified or secondary, **(d)** own calculation, **judgement / own estimate** = staff view.

This page is a staff-style research compilation, not official central-bank staff work. Not investment advice. After editing the JSON, run `python3 ../_build/build.py` and `python3 ../_build/leak_check.py`.

No nowcast-versus-outturn backtest chart exists: the first run of 1 Nov 2026 left no stored nowcast-outturn series, only a small calibration sample (n=11) that is named on the page.
