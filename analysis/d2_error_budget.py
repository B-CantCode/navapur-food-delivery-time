"""D2: where does the remaining error live?  (an "error budget")

For each group of orders we compare its share of the ROWS with its share of the squared error (SSE).
A group with a small row-share but a big SSE-share is where the model is weakest.
Then we try to fix the weak groups with a small extra model. If the fix does not help out of fold, we drop it.

Run (repo root):  python analysis/d2_error_budget.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from diag_common import load_orders, rmse, collided_rider_groups

orders = load_orders()
total_sse = (orders['res'] ** 2).sum()


def share_report(name, group):
    print('%-34s rows %6d (%4.1f%%) | RMSE %.2f | share of total SSE %4.1f%%' % (
        name, len(group), 100 * len(group) / len(orders), rmse(group['res']), 100 * (group['res'] ** 2).sum() / total_sse))


print('overall RMSE %.4f\n' % rmse(orders['res']))


# --- Group 1: trips that cross the river ----------------------------------------------------
crossing = orders[orders['cross_river'] == 1]
share_report('trips crossing the river', crossing)

print('\nIs the model biased on crossing trips? mean residual by bridge and direction:')
print(crossing.groupby(['bridge_id', 'bridge_dir'])['res'].agg(['count', 'mean', rmse]).round(2))

print('\nDoes the error grow with the detour? (8 groups by detour length)')
for _, part in crossing.groupby(pd.qcut(crossing['detour_km'], 8, labels=False, duplicates='drop')):
    print('  detour %.2f to %.2f km: mean residual %5.2f, RMSE %.2f' % (
        part['detour_km'].min(), part['detour_km'].max(), part['res'].mean(), rmse(part['res'])))


# --- Group 2: confused rider groups ---------------------------------------------------------
collided = collided_rider_groups(orders)
confused = orders[orders['rider_sig_rat_id'].isin(collided)]
print()
share_report('confused rider groups (%d groups)' % len(collided), confused)
print('  more than 8 min too LOW:  %.0f%% of these orders' % (100 * (confused['res'] > 8).mean()))
print('  more than 8 min too HIGH: %.0f%% of these orders' % (100 * (confused['res'] < -8).mean()))
print('  -> two clear camps: the fingerprint mixes fast and slow riders.')


# --- Can a small extra model fix either group? ----------------------------------------------
def try_to_fix(group, feature_names, label):
    """Predict the residual with LightGBM, out of fold. If RMSE goes down, the fix works."""
    group = group.reset_index(drop=True)
    predicted_residual = np.zeros(len(group))
    for learn, check in KFold(5, shuffle=True, random_state=7).split(group):
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=60,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=2, verbose=-1)
        model.fit(group.loc[learn, feature_names], group.loc[learn, 'res'])
        predicted_residual[check] = model.predict(group.loc[check, feature_names])
    before = rmse(group['res'])
    after = rmse(group['res'] - predicted_residual)
    print('  %-42s RMSE %.3f -> %.3f  (%s)' % (label, before, after, 'better' if after < before else 'WORSE'))


geometry = ['rest_cx', 'rest_cy', 'drop_cx', 'drop_cy', 's_rest_river', 's_drop_river', 'min_s_river', 'bridge_gap_km',
            'bridge_id', 'bridge_dir', 'detour_km', 'road_dist_km', 'dist_km', 'angle_rad', 'veh', 'hour_f', 'day_idx']
rider = ['partner', 'veh', 'rider_age', 'rider_rating', 'hour_f', 'day_idx', 'week_idx', 'week_mod_9',
         'rider_sig_rat_id', 'rsr_w9_id']

print('\nTrying to fix the weak groups with an extra model (out of fold):')
try_to_fix(crossing, geometry, 'crossing trips: geometry and time')
try_to_fix(confused, rider, 'confused riders: rider id and time')
try_to_fix(confused, list(dict.fromkeys(rider + geometry + ['items_count', 'order_value', 'restaurant_rating'])),
           'confused riders: all features')
print('\nIf every fix is WORSE, the leftover error is not explained by anything we can see: it is noise or hidden info.')
