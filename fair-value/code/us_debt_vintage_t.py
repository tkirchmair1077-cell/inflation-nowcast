"""US DEBT, spec section 5.3: at each origin t, the training rows s <= t use the debt history of the ALFRED vintage in force at t.
The reference quarter for row s is the quarter that was current at s (results/drivers_asof_US.csv DEBT_ref, as-of-s release timing).
Output: data/us_debt_vintage_t_panel.csv (rows = origin t, columns = row s). Fix round 1, Auditor point 5.
Port of phase-1 code/us_debt_vintage_t.py."""
import json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
RES = ROOT / "data"
al = pd.DataFrame(json.load(open(RAW / 'alfred_FYGFGDQ188S_allvintages.json'))['observations'])
al['date'] = pd.to_datetime(al.date); al['realtime_start'] = pd.to_datetime(al.realtime_start); al['realtime_end'] = pd.to_datetime(al.realtime_end)
al['value'] = pd.to_numeric(al.value, errors='coerce')
X = pd.read_csv(RES / 'drivers_asof_US.csv', parse_dates=['origin']).set_index('origin')
ref = pd.to_datetime(X.DEBT_ref)
first_v = al.realtime_start.min()
out = pd.DataFrame(index=X.index, columns=X.index, dtype=float)
for t in X.index:
    v = first_v if t < first_v else al[al.realtime_start <= t].realtime_start.max()
    snap = al[(al.realtime_start <= v) & (al.realtime_end >= v)].set_index('date').value
    for s in X.index[X.index <= t]:
        r = ref.loc[s]
        if pd.isna(r): continue
        out.loc[t, s] = snap.get(r, np.nan)
out.to_csv(RES / 'us_debt_vintage_t_panel.csv', float_format='%.6f')
asof = X.DEBT
diff = []
for t in X.index:
    for s in X.index[X.index <= t]:
        if np.isfinite(out.loc[t, s]) and np.isfinite(asof.loc[s]): diff.append(out.loc[t, s] - asof.loc[s])
diff = np.array(diff)
print('panel', out.shape, 'pairs', len(diff), 'share differing', float((np.abs(diff) > 1e-9).mean()) if len(diff) else None, 'max abs diff pp', float(np.abs(diff).max()) if len(diff) else None)
