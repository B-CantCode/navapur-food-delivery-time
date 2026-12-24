"""D4: the storm days as the physics model sees them, and the slowdown per vehicle on those days.

The physics model gives every day one multiplier on travel time. The storm days are the ones that
stand clearly apart. d3_hypotheses.py asks a similar question with a cruder rule (12% slower median
pace), which flags 24 days; this script uses the model's own days.

Run (repo root):  python analysis/d4_storm_days.py
"""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ['src', '.']
from s3_v49_physics import build_table, fit_physics_model

df, minutes, n_train, n_rest, n_hubs = build_table()
sizes = (n_rest, n_hubs, df['rider_sig_id'].max() + 1, df['rider_sig_rat_id'].max() + 1, df['rsr_w9_id'].max() + 1)
rows = np.arange(n_train)
day_factor = np.asarray(fit_physics_model(df, rows, minutes[rows], sizes)['dm'], float)

storm_day = day_factor > 1.1
normal = np.median(day_factor[~storm_day])
print('storm days:', int(storm_day.sum()), 'of', len(day_factor))
print('multiplier relative to a normal day: lowest storm day %.2f, highest other day %.2f'
      % (day_factor[storm_day].min() / normal, day_factor[~storm_day].max() / normal))

orders = df.iloc[:n_train].copy()
orders['pace'] = (minutes[:n_train] - 12) / orders['road_dist_km'].clip(lower=0.3)
long_trips = orders[orders['road_dist_km'] > 1.0].copy()
long_trips['storm'] = storm_day[long_trips['day_idx']]

names = {0: 'e-scooter', 1: 'motorcycle', 2: 'bicycle', 3: 'scooter'}
by_vehicle = long_trips.groupby(['veh', 'storm'])['pace'].median().unstack()
for code, ratio in (by_vehicle[True] / by_vehicle[False]).items():
    print('  %-11s %.2f x slower' % (names[code], ratio))

long_trips['value'] = pd.qcut(long_trips['order_value'], 3, labels=['low', 'mid', 'high'])
by_value = long_trips.groupby(['value', 'storm'], observed=True)['pace'].median().unstack()
for band, ratio in (by_value[True] / by_value[False]).items():
    print('  %-4s order value %.2f x slower' % (band, ratio))
