# Inflation breadth — JP (v1, public package)

- **Data date:** 2026-10 (monthly)
- **Share above threshold:** 52.0% (d, unrounded 52.032259)
- **Share below threshold:** 11.1% (d, unrounded 11.130657)
- **Diffusion (above − below):** +40.9 pp (d)
- **Z-score of diffusion vs 2011–2019:** +2.62 (d)
- **Thresholds:** strict > 2% / < 0%, 3-month trailing average of monthly shares
- **Component count (n used / n target):** 104 / 104
- **Breaks / sample notes:** The plotted shares are a 3-month trailing average of monthly shares. Official 2005 weights are n/a; 2010 weights are held through December 2010 (j). No concordance between classification vintages was invented. Fresh food and energy are included; memorandum items are excluded.

**Method (d):** Weighted share of official mixed leaves (finest minor groups plus mid-class leaves with no minor-group child), using official NSA year-on-year rates and official basket weights. Monthly shares are averaged over three months. Thresholds are greater than 2% and less than 0%.

Shares, diffusion and the z-score are authors' calculations (d) from official linked NSA indexes and official basket weights (V), renormalised each period over items with a published rate and a strictly positive weight. Thresholds are strict (`>` / `<`). This is a research prototype, not a sealed nowcast and not a trade input.
Credit and licence: see `credit.md`.

"Data and sources – caveats": see `vorbehalte.md` (file name kept for the breadth pipeline).
