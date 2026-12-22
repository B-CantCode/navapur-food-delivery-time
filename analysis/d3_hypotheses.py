"""D3: a driver's real-life ideas, tested one by one.

Each idea becomes a question with a number as the answer.
  1. Do storms hurt some vehicles more than others?
  2. Do storms hurt expensive orders more?
  3. Is cash-on-delivery slower (finding change)?
  4. Do big orders wait longer?

Run (repo root):  python analysis/d3_hypotheses.py
"""
import numpy as np
import pandas as pd

from diag_common import load_orders, VEHICLE_NAMES

orders = load_orders()

# A crude "minutes per km" for each order, using only trips longer than 1 km.
orders['pace'] = (orders['y'] - 12) / orders['road_dist_km'].clip(lower=0.3)
long_trips = orders[orders['road_dist_km'] > 1.0].copy()

# --- Which days are storm days? A day is slow if the most common vehicle's median pace is 12% above usual.
main_vehicle = long_trips['veh'].mode()[0]
day_pace = long_trips[long_trips['veh'] == main_vehicle].groupby('day_idx')['pace'].median()
slow_days = day_pace[day_pace > day_pace.median() * 1.12].index
long_trips['storm'] = long_trips['day_idx'].isin(slow_days).astype(int)
print('slow days found by this crude flag: %d of %d (the physics model finds 19)' % (len(slow_days), orders['day_idx'].nunique()))


# --- Idea 1: storm x vehicle ---------------------------------------------------------------
print('\nIDEA 1. Storm vs normal pace, by vehicle (ratio of the median minutes per km)')
table = long_trips.groupby(['veh', 'storm'])['pace'].median().unstack()
table['ratio'] = table[1] / table[0]
table.index = [VEHICLE_NAMES[int(v)] for v in table.index]
print(table.round(3).rename(columns={0: 'normal', 1: 'storm'}))
print('-> if one vehicle were storm-proof its ratio would be near 1. None is.')


# --- Idea 2: storm x order value ----------------------------------------------------------
print('\nIDEA 2. Storm vs normal pace, by order value (3 equal groups)')
long_trips['value_group'] = pd.qcut(long_trips['order_value'], 3, labels=['low', 'mid', 'high'])
table = long_trips.groupby(['value_group', 'storm'], observed=True)['pace'].median().unstack()
table['ratio'] = table[1] / table[0]
print(table.round(3).rename(columns={0: 'normal', 1: 'storm'}))
print('-> flat ratios: the storm does not care how expensive the order is.')


# --- Idea 3: cash on delivery -------------------------------------------------------------
# Plain least squares:  minutes = c0 + c1*physics_guess + c2*cash + c3*value + c4*cash*value + c5*items + c6*cash*items
print('\nIDEA 3. Cash effect (least squares, coefficient +- standard error)')
data = orders.assign(cash=orders['is_cod'], cash_value=orders['is_cod'] * orders['order_value'],
                     cash_items=orders['is_cod'] * orders['items_count'])
names = ['als_pred', 'cash', 'order_value', 'cash_value', 'items_count', 'cash_items']
A = np.column_stack([np.ones(len(data))] + [data[n].values for n in names])
coefficients, *_ = np.linalg.lstsq(A, data['y'].values, rcond=None)
leftover = data['y'].values - A @ coefficients
standard_error = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * leftover.var())
for name, c, e in zip(['constant'] + names, coefficients, standard_error):
    print('  %-12s %8.4f +- %.4f' % (name, c, e))
print('-> the cash effect is small, and it does not grow with order value.')


# --- Idea 4: big orders -------------------------------------------------------------------
print('\nIDEA 4. Minutes by number of items')
bins = [0, 1, 2, 3, 5, 8, 12, 20, 60]
groups = orders.groupby(pd.cut(orders['items_count'], bins))
summary = pd.DataFrame({
    'orders': groups.size(),
    'mean minutes': groups['y'].mean(),
    'mean physics guess': groups['als_pred'].mean(),
    'extra beyond physics': groups.apply(lambda g: (g['y'] - g['als_pred']).mean()),
})
print(summary.round(2))
print('largest order has %d items' % orders['items_count'].max())
print('-> time rises roughly in a straight line with items; there are almost no huge orders.')
