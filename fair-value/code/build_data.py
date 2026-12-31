"""Phase 1 data build for fv10y: curves, origins, drivers as-of each origin.
Port of the audited Phase 1 build_data.py. Paths are repo-local. The cut-off is
the latest date present in the curve files, not a frozen Phase 1 date.
Spec PHASE0_SPEC.md sections 3, 6, 7. Deviations D1, D5, D6 kept.
"""
import json, re, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = str(ROOT / "raw")
RES = str(ROOT / "data")
CHK = ROOT / "checks"
CHK.mkdir(parents=True, exist_ok=True)
Path(RES).mkdir(parents=True, exist_ok=True)

mats = np.arange(1, 121)

def svensson(m, b0, b1, b2, b3, t1, t2):
    x1 = m / t1; x2 = m / t2
    return b0 + b1 * (1 - np.exp(-x1)) / x1 + b2 * ((1 - np.exp(-x1)) / x1 - np.exp(-x1)) + b3 * ((1 - np.exp(-x2)) / x2 - np.exp(-x2))

def read_bbk(f):
    d = pd.read_csv(f, encoding='utf-8-sig', skiprows=9, header=None, names=['date', 'v', 'flag'])
    d = d[d.v != '.'].copy(); d['date'] = pd.to_datetime(d.date); d['v'] = d.v.astype(float)
    return d.set_index('date').v

qc = {}
# ---------- Bund curve ----------
P = pd.DataFrame({k: read_bbk(f'{RAW}/bbk_p_{k}.csv') for k in ['B0', 'B1', 'B2', 'B3', 'T1', 'T2']})
pub = pd.DataFrame({m: read_bbk(f'{RAW}/bbk_{m}.csv') for m in ['R01XX', 'R03XX', 'R10XX']})
qc['bbk_param_rows'] = int(len(P)); qc['bbk_first'] = str(P.index.min().date()); qc['bbk_last'] = str(P.index.max().date())
qc['bbk_param_nan'] = int(P.isna().sum().sum()); qc['bbk_dup_dates'] = int(P.index.duplicated().sum())
Z = pd.DataFrame({n: svensson(n / 12.0, P.B0, P.B1, P.B2, P.B3, P.T1, P.T2) for n in mats}, index=P.index)  # annual-discrete percent
chk = {}
for m, n in [('R01XX', 12), ('R03XX', 36), ('R10XX', 120)]:
    j = pd.concat([Z[n], pub[m]], axis=1, keys=['calc', 'pub']).dropna()
    diff_bp = (j.calc - j.pub).abs() * 100
    chk[m] = dict(n=int(len(j)), max_abs_bp=float(diff_bp.max()), n_over_1bp=int((diff_bp > 1).sum()),
                  max_abs_bp_if_pub_2dp=float(((j.calc.round(2) - j.pub).abs() * 100).max()))
qc['svensson_reproduction'] = chk
Zcc = 100 * np.log(1 + Z / 100)          # continuous compounding
Zcc.to_csv(f'{RES}/curves_bund_zero_cc_monthly_grid.csv', float_format='%.6f')
pub.to_csv(f'{RES}/bbk_published_zeros.csv')

# ---------- US curves ----------
g = pd.read_csv(f'{RAW}/gsw_feds200628.csv', skiprows=9); g['Date'] = pd.to_datetime(g.Date)
g = g[g.BETA0.notna()].set_index('Date')
G = pd.DataFrame({n: svensson(n / 12.0, g.BETA0, g.BETA1, g.BETA2, g.BETA3, g.TAU1, g.TAU2) for n in mats}, index=g.index)
chk = {}
for col, n in [('SVENY01', 12), ('SVENY10', 120)]:
    d = (G[n] - g[col]).abs() * 100
    chk[col] = dict(n=int(len(d)), max_abs_bp=float(d.max()))
qc['gsw_reproduction'] = chk
qc['gsw_first'] = str(g.index.min().date()); qc['gsw_last'] = str(g.index.max().date())
G.to_csv(f'{RES}/curves_us_gsw_zero_cc_monthly_grid.csv', float_format='%.6f')
a = pd.read_excel(f'{RAW}/acm_nyfed.xls', sheet_name='ACM Daily')
a['DATE'] = pd.to_datetime(a.DATE, format='%d-%b-%Y'); a = a.set_index('DATE')
qc['acm_first'] = str(a.index.min().date()); qc['acm_last'] = str(a.index.max().date())
qc['acm_identity_max_abs'] = float((a.ACMY10 - a.ACMRNY10 - a.ACMTP10).abs().max())
a[['ACMY10', 'ACMRNY10', 'ACMTP10']].to_csv(f'{RES}/acm_us_daily_10y.csv')

def month_end(idx):
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period('M')).max().values)

orig_us = month_end(a.index)
orig_de = month_end(Zcc.index)
qc['origins_us'] = [str(orig_us.min().date()), str(orig_us.max().date()), len(orig_us)]
qc['origins_de'] = [str(orig_de.min().date()), str(orig_de.max().date()), len(orig_de)]
qc['cutoff'] = str(max(a.index.max(), Zcc.index.max()).date())

# ---------- drivers ----------
def parse_spf_release():
    rel = {}; yr = None
    for l in open(f'{RAW}/spf_release_dates.txt', encoding='utf-8', errors='ignore'):
        m = re.match(r'^\s*(?:(\d{4})\s+)?Q([1-4])\s+(\S+)\s+(\S+)', l)
        if m:
            if m.group(1): yr = int(m.group(1))
            try: rel[(yr, int(m.group(2)))] = pd.to_datetime(re.sub(r'\*+', '', m.group(4)), format='%m/%d/%y')
            except Exception: pass
    return rel
rel = parse_spf_release()
d = pd.read_excel(f'{RAW}/spf_dispersion_1.xlsx', sheet_name='CPI10', header=None)
i0 = d.index[d[0] == 'Survey_Date(T)'][0]
dd = d.iloc[i0 + 1:, :4]; dd.columns = ['q', 'p25', 'p75', 'd1']
dd = dd[dd.q.astype(str).str.match(r'^\d{4}Q\d$')]
us_disp = []
for q, v in zip(dd.q, pd.to_numeric(dd.d1, errors='coerce')):
    y, qq = int(q[:4]), int(q[-1])
    if np.isfinite(v) and (y, qq) in rel:
        us_disp.append(dict(ref=q, avail=rel[(y, qq)], value=float(v)))
    elif np.isfinite(v):
        qc.setdefault('us_disp_no_release_date', []).append(q)
us_disp = pd.DataFrame(us_disp)
qc['us_disp'] = [us_disp.ref.iloc[0], us_disp.ref.iloc[-1], len(us_disp)]

e = pd.read_csv(f'{RAW}/ecb_spf_lt_var.csv')
ea_disp = []
for t, v in zip(e.TIME_PERIOD, e.OBS_VALUE):
    y, qq = int(t[:4]), int(t[-1])
    avail = pd.Timestamp(y, 3 * qq - 1, 1) + pd.offsets.MonthEnd(0)   # spec section 6: last day of the second month of that quarter (D5 fix; was 2*qq)
    ea_disp.append(dict(ref=t, avail=avail, value=float(np.sqrt(v))))
ea_disp = pd.DataFrame(ea_disp)
qc['ea_disp'] = [ea_disp.ref.iloc[0], ea_disp.ref.iloc[-1], len(ea_disp)]

# US debt vintages (ALFRED, output_type=1: columns per vintage)
al = json.load(open(f'{RAW}/alfred_FYGFGDQ188S_allvintages.json'))['observations']
al = pd.DataFrame(al); al['date'] = pd.to_datetime(al.date); al['realtime_start'] = pd.to_datetime(al.realtime_start); al['realtime_end'] = pd.to_datetime(al.realtime_end)
al['value'] = pd.to_numeric(al.value, errors='coerce')
qc['alfred_debt_first_vintage'] = str(al.realtime_start.min().date()); qc['alfred_debt_rows'] = int(len(al))

def eurostat(f):
    j = json.load(open(f)); idx = j['dimension']['time']['category']['index']; vals = {int(k): v for k, v in j['value'].items()}
    return pd.Series({k: vals[i] for k, i in idx.items() if i in vals}).sort_index()
de_debt = eurostat(f'{RAW}/eu_debt_de.json'); ea_gdp = eurostat(f'{RAW}/eu_gdp_ea20.json')
def q_end(q):
    y, qq = int(q[:4]), int(q[-1]); return pd.Timestamp(y, 3 * qq, 1) + pd.offsets.MonthEnd(0)
de_debt_av = pd.DataFrame(dict(ref=de_debt.index, avail=[q_end(q) + pd.DateOffset(months=3) for q in de_debt.index], value=de_debt.values))
ea_gdp_av = pd.DataFrame(dict(ref=ea_gdp.index, avail=[q_end(q) + pd.DateOffset(months=2) for q in ea_gdp.index], value=ea_gdp.values))
qc['de_debt'] = [de_debt.index[0], de_debt.index[-1], len(de_debt)]
qc['ea_gdp'] = [ea_gdp.index[0], ea_gdp.index[-1], len(ea_gdp)]

m = pd.DataFrame(json.load(open(f'{RAW}/fd_mspd_table1.json'))['data'])
m['record_date'] = pd.to_datetime(m.record_date); m['amt'] = pd.to_numeric(m.debt_held_public_mil_amt)
m = m[m.security_class_desc != 'Federal Financing Bank']
piv = m.pivot_table(index='record_date', columns='security_class_desc', values='amt', aggfunc='sum').fillna(0.0)
bill = 100 * piv['Bills'] / piv.sum(axis=1)
def fifth_bday_next_month(d):
    start = (d + pd.offsets.MonthBegin(1))
    days = pd.bdate_range(start, start + pd.Timedelta(days=12))
    return days[4]
bill_av = pd.DataFrame(dict(ref=[str(x.date()) for x in bill.index], avail=[fifth_bday_next_month(x) for x in bill.index], value=bill.values))
qc['bill_share'] = [bill_av.ref.iloc[0], bill_av.ref.iloc[-1], len(bill_av), float(bill.iloc[-1])]

ilm = pd.read_csv(f'{RAW}/ecb_ilm_assets.csv')
def week_friday(w):
    y, wk = w.split('-W'); return pd.Timestamp.fromisocalendar(int(y), int(wk), 5)
ilm['friday'] = [week_friday(w) for w in ilm.TIME_PERIOD]
ilm['pub'] = ilm.friday + pd.Timedelta(days=4)              # following Tuesday
ilm['avail'] = [p + pd.offsets.BDay(1) for p in ilm.pub]    # next business day after publication
ilm = ilm.sort_values('friday')
qc['ilm'] = [ilm.TIME_PERIOD.iloc[0], ilm.TIME_PERIOD.iloc[-1], len(ilm), str(ilm.friday.iloc[0].date()), str(ilm.friday.iloc[-1].date())]

def asof_simple(df, t):
    k = df[df.avail <= t]
    if len(k) == 0: return None
    r = k.iloc[-1]; return dict(value=float(r.value), ref=str(r.ref), avail=str(pd.Timestamp(r.avail).date()))

def asof_debt_us(t):
    v = al.realtime_start.min() if t < al.realtime_start.min() else al[al.realtime_start <= t].realtime_start.max()
    # vintage in force on v: rows whose real-time interval covers v (ALFRED realtime_start/realtime_end)
    snap = al[(al.realtime_start <= v) & (al.realtime_end >= v)].sort_values('date')
    if t < al.realtime_start.min():
        # DEVIATION D1 (bug fix): the first vintage contains observations through 2012-Q2; keep only reference
        # quarters whose assumed release (quarter end + 3 months) is on or before the origin, to prevent look-ahead.
        qend = snap.date + pd.offsets.QuarterEnd(0)
        snap = snap[(qend + pd.DateOffset(months=3)) <= t]
    if len(snap) == 0: return None
    r = snap.iloc[-1]
    first_rel = al[al.date == r.date].realtime_start.min()
    return dict(value=float(r.value), ref=str(r.date.date()), avail=str(first_rel.date()), vintage=str(v.date()),
                vintage_class='B' if t < al.realtime_start.min() else 'A')

def realised_vol(series, t):
    s = series[series.index <= t]
    if len(s) < 64: return None
    dch = s.diff().iloc[-63:]
    return float(dch.std(ddof=1) * np.sqrt(252))

rows = {'US': [], 'DE': []}
for t in orig_us:
    r = dict(origin=str(t.date()))
    x1 = asof_simple(us_disp, t); x2 = asof_debt_us(t); x3 = asof_simple(bill_av, t); v = realised_vol(a.ACMY10, t)
    for nm, xx in [('DISP', x1), ('SUPPLY', x3)]:
        r[nm] = xx['value'] if xx else np.nan; r[nm + '_ref'] = xx['ref'] if xx else ''; r[nm + '_avail'] = xx['avail'] if xx else ''
    r['DEBT'] = x2['value'] if x2 else np.nan; r['DEBT_ref'] = x2['ref'] if x2 else ''; r['DEBT_avail'] = x2['avail'] if x2 else ''
    r['DEBT_vintage'] = x2['vintage'] if x2 else ''; r['DEBT_class'] = x2['vintage_class'] if x2 else ''
    r['VOL'] = v if v is not None else np.nan
    rows['US'].append(r)
r10_cc = 100 * np.log(1 + pub['R10XX'] / 100)
assets = ilm.set_index('friday').OBS_VALUE
for t in orig_de:
    r = dict(origin=str(t.date()))
    x1 = asof_simple(ea_disp, t); x2 = asof_simple(de_debt_av, t); gd = asof_simple(ea_gdp_av, t)
    k = ilm[ilm.avail <= t]
    r['DISP'] = x1['value'] if x1 else np.nan; r['DISP_ref'] = x1['ref'] if x1 else ''; r['DISP_avail'] = x1['avail'] if x1 else ''
    r['DEBT'] = x2['value'] if x2 else np.nan; r['DEBT_ref'] = x2['ref'] if x2 else ''; r['DEBT_avail'] = x2['avail'] if x2 else ''
    if len(k) and gd:
        last = k.iloc[-1]
        r['SUPPLY'] = 100 * float(last.OBS_VALUE) / (4 * float(gd['value'])); r['SUPPLY_ref'] = last.TIME_PERIOD
        r['SUPPLY_avail'] = str(pd.Timestamp(last.avail).date()); r['GDP_ref'] = gd['ref']; r['GDP_avail'] = gd['avail']
    else:
        r['SUPPLY'] = np.nan
    # spec section 6: DE VOL on the published Bundesbank 10Y zero R10XX, converted to continuous compounding (fix round 1)
    v = realised_vol(r10_cc, t); r['VOL'] = v if v is not None else np.nan
    rows['DE'].append(r)
for mk in rows:
    df = pd.DataFrame(rows[mk])
    for c in ['DISP', 'DEBT', 'SUPPLY']:
        if c + '_avail' in df:
            df[c + '_age_days'] = (pd.to_datetime(df.origin) - pd.to_datetime(df[c + '_avail'], errors='coerce')).dt.days
    df.to_csv(f'{RES}/drivers_asof_{mk}.csv', index=False, float_format='%.6f')
    full = df.dropna(subset=['DISP', 'DEBT', 'SUPPLY', 'VOL'])
    qc[f'drivers_{mk}_first_complete'] = full.origin.iloc[0] if len(full) else None
    qc[f'drivers_{mk}_missing_after_first_complete'] = int(df[df.origin >= full.origin.iloc[0]][['DISP', 'DEBT', 'SUPPLY', 'VOL']].isna().any(axis=1).sum()) if len(full) else None

# daily yield lines for the page (not a model input except DGS10 display)
dgs = pd.read_csv(f'{RAW}/dgs10.csv')
dcol = 'observation_date' if 'observation_date' in dgs.columns else dgs.columns[0]
vcol = 'DGS10' if 'DGS10' in dgs.columns else dgs.columns[1]
dgs[dcol] = pd.to_datetime(dgs[dcol]); dgs[vcol] = pd.to_numeric(dgs[vcol], errors='coerce')
dgs = dgs.dropna().rename(columns={dcol: 'date', vcol: 'DGS10'})
us_daily = a[['ACMY10', 'ACMRNY10', 'ACMTP10']].copy()
us_daily.index.name = 'date'
us_daily = us_daily.join(dgs.set_index('date')['DGS10'], how='outer')
us_daily.to_csv(f'{RES}/daily_us_yields.csv', float_format='%.6f')
de_daily = pd.DataFrame({'R10XX': pub['R10XX']})
de_daily['R10XX_cc'] = 100 * np.log(1 + de_daily['R10XX'] / 100)
de_daily.to_csv(f'{RES}/daily_de_yields.csv', float_format='%.6f')
dgs.to_csv(f'{RES}/dgs10.csv', index=False)

json.dump(qc, open(CHK / 'data_qc.json', 'w'), indent=1, default=str)
print(json.dumps(qc, indent=1, default=str))
