# ECB Staff Desk public page

Publish set for GitHub Pages (`inflation-nowcast/`).

- `index.html` — page (HTML + CSS + vanilla JS). Embeds a fallback copy of `data/desk.json` and, when served over HTTP, tries to fetch the JSON.
- `data/desk.json` — figures and text from the desk’s saved notes. Do not invent numbers.
- `charts/` — ECB wage tracker (ECB Data Portal series, fetched 23 Dec 2026; press release 18 Dec 2026) and euro-area HICP nowcast-versus-actual backtest (inflation-nowcast model backtest of 6 Nov 2026, extended to the November 2026 final on 23 Dec 2026; no new model is estimated); and 12 leading-indicator charts (inflation, labour, growth), as of 28 Dec 2026, 06:33 Europe/Zurich.
- `README.md` — this file.

**As of:** 31 Dec 2026, 06:35 Europe/Zurich (page commentary); data refreshed 31 Dec 2026. Own baseline as of 14 Dec 2026. Leading-indicator section: 28 Dec 2026, 06:33 Europe/Zurich.
**Source:** ECB Staff Desk commentary and public data releases (Eurostat, ECB Data Portal, FRED/EIA) to 29 Dec 2026 (ECB AAA yield curve and Brent 29 Dec 2026, CISS 25 Dec 2026, Eurostat Q3 GDP dataset update 23 Dec 2026, November HICP final 17 Dec 2026); leading-indicator charts and staff reads from the public leading-indicator panel of 28 Dec 2026.

Page section order: 1 Current state (followed by the Governing Council hawk-dove barometer, FIPI-EA, inflation breadth, real policy rate and base effects); 2 Staff view; 3 Leading indicators (three blocks: Inflation, Labour, Growth); 4 10Y Treasury: where the move comes from; 5 Nowcasts; 6 Baseline; 7 Key data since last update; 8 Upcoming calendar; 9 Charts (wage tracker and HICP backtest); then data and sources – caveats.

The leading-indicator charts carry “Staff view, not ECB staff projections.” The AAA 10y–3m spread is labelled a recession-risk indicator, not a growth lead, and the linear-GDP null is stated (staff decision, 12 Nov 2026, 19:31 Europe/Zurich). The wage tracker, ESI and Indeed Hiring Lab posted-wage tracker are labelled coincident/diagnostic. Computed figures are (d) and pseudo-real-time on final vintages. October 2026 HICP is final; the latest is the November 2026 final (Eurostat, 17 Dec 2026). A recession probit versus CEPR dates is not yet tested (n/a).

Omitted: a third-party euro-area GDP nowcast tracker marked internal-only; survey-consensus figures; licensed bank, broker and private-survey datasets; licensed money-market benchmark rates. The Q4 2026 HICP own estimate is 3.80% (d), shown as 3.8 in the baseline table.

Quality labels: **V** verified, **U** unverified, **(d)** derived, **own estimate** = staff judgment.

This page is a staff-style research compilation, not official central-bank staff work. Not investment advice. After editing the JSON, run `python3 ../_build/build.py` and `python3 ../_build/leak_check.py`.
