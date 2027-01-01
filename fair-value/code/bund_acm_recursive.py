"""Recursive (real-time) Bund ACM decomposition at each month-end origin, expanding window from 1997-08-07. Spec section 4.
Port of phase-1 code/bund_acm_recursive.py. Paths are repo-local."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from acm import acm_estimate
mats = np.arange(1, 121)
Z = pd.read_csv(ROOT / 'data' / 'curves_bund_zero_cc_monthly_grid.csv', index_col=0, parse_dates=True); Z.columns = mats
per = Z.index.to_period('M')
me_dates = pd.DatetimeIndex(pd.Series(Z.index, index=Z.index).groupby(per).max().values)
rows = []; ident = 0.0
for t in me_dates:
    if t < pd.Timestamp('1999-12-01'): continue
    Zd = Z[Z.index <= t]
    me = Zd.groupby(Zd.index.to_period('M')).tail(1)
    if len(me) < 24: continue
    r = acm_estimate(me.values, Zd.iloc[[-1]].values, mats)
    f, rn, tp = r['fitted'][0, 119], r['rn'][0, 119], r['tp'][0, 119]
    ident = max(ident, abs(f - rn - tp) * 100)
    rows.append(dict(origin=t, y_acm_fit10=f, E10=rn, TP10=tp, z10_curve=float(Z.loc[t, 120]), n_months=len(me)))
out = pd.DataFrame(rows)
out.to_csv(ROOT / 'data' / 'bund_acm_realtime_monthly.csv', index=False, float_format='%.6f')
chk = dict(n_origins=int(len(out)), first=str(out.origin.iloc[0].date()), last=str(out.origin.iloc[-1].date()),
           identity_max_abs_bp=float(ident),
           fit_vs_curve_mad_bp=float((out.y_acm_fit10 - out.z10_curve).abs().mean() * 100))
(ROOT / 'checks').mkdir(parents=True, exist_ok=True)
json.dump(chk, open(ROOT / 'checks' / 'bund_acm_checks.json', 'w'), indent=1)
print(json.dumps(chk, indent=1)); print(out.iloc[::24].round(3).to_string())
