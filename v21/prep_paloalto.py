"""Measured charging sessions: City of Palo Alto public chargers (open data; copy distributed in
github.com/angiejwkim/EV-charging-analysis, stations.csv). Builds 48-h test scenarios from 2016-2017 days and an
independent, history-based nominal departure estimate fitted on 2013-2015 sessions only:
  dwell_hat = median dwell of training sessions at the same station, same 3-h arrival bin and same day type
              (weekday/weekend); fall back to station x day type, then to arrival bin x day type.
Session filters: Level 2, park duration 1-16 h, energy >= 1 kWh.  Writes data/paloalto.json."""
import sys, json, numpy as np, pandas as pd
src = sys.argv[1]
s = pd.read_csv(src, low_memory=False, usecols=['Station Name', 'Start Date', 'Port Type', 'Energy (kWh)', 'Year', 'Month',
                                                  'Day', 'Hour', 'Park Duration', 'Charge Duration'])
s = s[(s['Port Type'] == 'Level 2') & (s['Park Duration'] >= 60) & (s['Park Duration'] <= 16 * 60) & (s['Energy (kWh)'] >= 1)]
s['minute'] = s['Start Date'].str.split(' ').str[1].str.split(':').str[1].astype(int)
s['date'] = pd.to_datetime(dict(year=s.Year, month=s.Month, day=s.Day), errors='coerce')
s = s.dropna(subset=['date'])
s['arr_h'] = s.Hour + s.minute / 60.0
s['wkend'] = (s.date.dt.dayofweek >= 5).astype(int)
s['bin'] = (s.Hour // 3).astype(int)
s['dwell_h'] = s['Park Duration'] / 60.0
tr = s[(s.Year >= 2013) & (s.Year <= 2015)]; te = s[s.Year >= 2016]
m1 = tr.groupby(['Station Name', 'bin', 'wkend']).dwell_h.median()
m2 = tr.groupby(['Station Name', 'wkend']).dwell_h.median()
m3 = tr.groupby(['bin', 'wkend']).dwell_h.median()
def pred(r):
    for m, k in ((m1, (r['Station Name'], r['bin'], r['wkend'])), (m2, (r['Station Name'], r['wkend'])), (m3, (r['bin'], r['wkend']))):
        if k in m.index:
            return float(m.loc[k])
    return float(tr.dwell_h.median())
te = te.copy(); te['dwell_hat'] = te.apply(pred, axis=1)
err = te.dwell_hat - te.dwell_h
stats = dict(n_train=int(len(tr)), n_test=int(len(te)), mae_h=float(err.abs().mean()), median_abs_h=float(err.abs().median()),
             share_late_gt_0p5h=float((err > 0.5).mean()), share_early_gt_0p5h=float((err < -0.5).mean()),
             q05=float(err.quantile(.05)), q95=float(err.quantile(.95)), dwell_median_h=float(te.dwell_h.median()),
             energy_median=float(te['Energy (kWh)'].median()))
days = []
for d, g in te.groupby('date'):
    g = g[(g.arr_h >= 6) & (g.arr_h <= 21)]
    if len(g) >= 20:
        days.append(dict(date=str(d.date()), sessions=[dict(arr_h=float(r.arr_h), dwell_h=float(r.dwell_h), dwell_hat=float(r.dwell_hat),
                                                            energy=float(r['Energy (kWh)']), station=r['Station Name']) for _, r in g.iterrows()]))
stats['n_days'] = len(days)
json.dump(dict(stats=stats, days=days), open('data/paloalto.json', 'w'))
print(json.dumps(stats, indent=1))
