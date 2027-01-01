"""FV and bands. Port of phase-1 run_fv.py fit_tp / OOS / band logic.
Outcomes and the dual-TF diagnostic are omitted: they are not shown on the page
and the dual-TF signal file is not a public input. Model, drivers, window and
thresholds are unchanged. Spec sections 5-7. Deviation D2 and D7 kept.
"""
import json, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data'
mats = np.arange(1, 121)

acm = pd.read_csv(RES / 'acm_us_daily_10y.csv', index_col=0, parse_dates=True)
bund = pd.read_csv(RES / 'bund_acm_realtime_monthly.csv', parse_dates=['origin']).set_index('origin')
Zb = pd.read_csv(RES / 'curves_bund_zero_cc_monthly_grid.csv', index_col=0, parse_dates=True)
Zb.columns = mats
bund['curve10'] = Zb[120].reindex(bund.index).values
bund['fit_err_bp'] = (bund.y_acm_fit10 - bund.curve10) * 100
# DEVIATION D2: recursive Bund ACM origins whose fitted 10Y misses the curve 10Y by > 10 bp (early short-sample
# instability, 2000-04..2003-06) are invalid decompositions: no FV, excluded from the TP regression.
bund['valid'] = bund.fit_err_bp.abs() <= 10

def month_end(idx):
    s = pd.Series(idx, index=idx); return pd.DatetimeIndex(s.groupby(idx.to_period('M')).max().values)

dec = {}
us_me = month_end(acm.index)
dec['US'] = pd.DataFrame(dict(y=acm.ACMY10.reindex(us_me).values, E=acm.ACMRNY10.reindex(us_me).values, TP=acm.ACMTP10.reindex(us_me).values), index=us_me)
b = bund.copy(); b.loc[~b.valid, ['y_acm_fit10', 'E10', 'TP10']] = np.nan
dec['DE'] = pd.DataFrame(dict(y=b.y_acm_fit10, E=b.E10, TP=b.TP10), index=b.index)

DEBT_VT = pd.read_csv(RES / 'us_debt_vintage_t_panel.csv', index_col=0, parse_dates=True); DEBT_VT.columns = pd.to_datetime(DEBT_VT.columns)
drivers = {mk: pd.read_csv(RES / f'drivers_asof_{mk}.csv', parse_dates=['origin']).set_index('origin') for mk in ['US', 'DE']}

def fit_tp(mk):
    D = dec[mk]; X = drivers[mk]
    out = []
    for t in D.index:
        if t < pd.Timestamp('2000-01-01'): continue
        idx = D.index[(D.index <= t)]
        rows = []
        for s in idx:
            if s not in X.index or not np.isfinite(D.loc[s, 'TP']): continue
            xs = X.loc[s, ['DISP', 'DEBT', 'SUPPLY', 'VOL']].astype(float)
            if mk == 'US':
                # spec section 5.3: driver values are the vintages available at t (fix round 1, Auditor point 5)
                xs['DEBT'] = DEBT_VT.loc[t, s]
            if xs.isna().any(): continue
            rows.append((s, D.loc[s, 'TP'], *xs.values))
        rec = dict(origin=t, n_train=len(rows))
        xt = X.loc[t, ['DISP', 'DEBT', 'SUPPLY', 'VOL']].astype(float) if t in X.index else pd.Series([np.nan] * 4)
        if len(rows) >= 60 and np.isfinite(D.loc[t, 'TP']) and not xt.isna().any():
            R = np.array([r[1:] for r in rows], float)
            yv = R[:, 0]; Xd = R[:, 1:]
            sd = Xd.std(axis=0, ddof=1); sd[sd == 0] = 1.0
            Xs = (Xd - Xd.mean(axis=0)) / sd
            A = np.column_stack([np.ones(len(Xs)), Xs])
            cond = float(np.linalg.cond(A))
            if cond > 30:
                lam = 0.01 * len(Xs)
                Ppen = np.diag([0, lam, lam, lam, lam])
                beta_s = np.linalg.solve(A.T @ A + Ppen, A.T @ yv); ridge = True
            else:
                beta_s, *_ = np.linalg.lstsq(A, yv, rcond=None); ridge = False
            xts = (xt.values - Xd.mean(axis=0)) / sd
            tpn = float(beta_s[0] + xts @ beta_s[1:])
            beta_raw = beta_s[1:] / sd
            rec.update(TP_normal=tpn, cond=cond, ridge=ridge, b_DISP=beta_raw[0], b_DEBT=beta_raw[1], b_SUPPLY=beta_raw[2], b_VOL=beta_raw[3],
                       y=D.loc[t, 'y'], E=D.loc[t, 'E'], TP=D.loc[t, 'TP'])
            rec['FV'] = rec['E'] + tpn; rec['G'] = rec['TP'] - tpn
        out.append(rec)
    return pd.DataFrame(out).set_index('origin')

fv = {mk: fit_tp(mk) for mk in ['US', 'DE']}

info = {}
for mk in ['US', 'DE']:
    F = fv[mk]
    ok = F[F.FV.notna() & (F.index >= pd.Timestamp('2010-01-31'))]
    first_oos = ok.index[0]
    oos = F[(F.index >= first_oos) & F.FV.notna()].copy()
    sig = []
    Gv = oos.G.values
    for i in range(len(oos)):
        sig.append(np.std(Gv[i - 60:i], ddof=1) if i >= 60 else np.nan)
    oos['sigma'] = sig
    oos['breach'] = np.where(oos.sigma.isna(), '', np.where(oos.G >= oos.sigma, 'rich', np.where(oos.G <= -oos.sigma, 'cheap', 'inside')))
    oos['breach2'] = np.where(oos.sigma.isna(), '', np.where(oos.G >= 2 * oos.sigma, 'rich', np.where(oos.G <= -2 * oos.sigma, 'cheap', 'inside')))
    fv[mk] = oos
    banded = oos[oos.sigma.notna()]
    info[mk] = dict(first_oos=str(first_oos.date()), first_banded=str(banded.index[0].date()), n_oos=int(len(oos)),
                    ridge_origins=[str(x.date()) for x in oos[oos.ridge == True].index])
    oos.to_csv(RES / f'fv_monthly_{mk}.csv', float_format='%.6f')

(ROOT / 'checks').mkdir(parents=True, exist_ok=True)
json.dump(info, open(ROOT / 'checks' / 'fv_info.json', 'w'), indent=1)
print(json.dumps(info, indent=1))
for mk in ['US', 'DE']:
    F = fv[mk]
    last = F.iloc[-1]
    print(mk, 'last', F.index[-1].date(), 'y', round(float(last.y), 4), 'FV', round(float(last.FV), 4),
          'G', round(float(last.G), 4), 'sigma', None if not np.isfinite(last.sigma) else round(float(last.sigma), 4))
