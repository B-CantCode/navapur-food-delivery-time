"""D1: the noise has a shape, so there is a score floor.

Question: if we had a PERFECT model, how big would the leftover error still be?
Idea:     look at the mistakes on a "clean" slice of orders where we understand the structure
          (no river crossing, no confused rider group, no storm day). What is left there is mostly noise.

Run (repo root):  python analysis/d1_noise.py
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from diag_common import load_orders, rmse, robust_sd, collided_rider_groups

orders = load_orders()
print('all orders: %d | out-of-fold RMSE of the model: %.4f' % (len(orders), rmse(orders['res'])))


# --- Step 1: pick the clean slice -----------------------------------------------------------
# Storm days: a crude flag. A day is "slow" if its median minutes-per-km is 12% above the usual median.
orders['pace'] = (orders['y'] - 12) / orders['road_dist_km'].clip(lower=0.3)
long_trips = orders[orders['road_dist_km'] > 1.0]
day_pace = long_trips.groupby('day_idx')['pace'].median()
slow_days = day_pace[day_pace > day_pace.median() * 1.12].index
orders['storm'] = orders['day_idx'].isin(slow_days)

collided = collided_rider_groups(orders)
clean = orders[(orders['cross_river'] == 0) & (~orders['rider_sig_rat_id'].isin(collided)) & (~orders['storm'])]
print('clean slice: %d orders (no river crossing, no confused rider group, no storm day)' % len(clean))


# --- Step 2: how big is the noise, relative to the trip time? -------------------------------
relative_mistake = clean['res'] / clean['pred']
spread = robust_sd(relative_mistake)
print('\nrobust sd of (mistake / prediction): %.3f  (about %.1f%% of the trip time)' % (spread, 100 * spread))


# --- Step 3: is it a bell curve? Compare the tails ------------------------------------------
median = np.median(relative_mistake)
beyond_plus = (relative_mistake > median + 3 * spread).mean()
beyond_minus = (relative_mistake < median - 3 * spread).mean()
print('share beyond +3 robust sd: %.4f   (a bell curve has %.4f)' % (beyond_plus, 1 - norm.cdf(3)))
print('share beyond -3 robust sd: %.4f' % beyond_minus)
print('-> the upper tail is heavy: some deliveries simply go wrong.')


# Quantile check: does the middle of the distribution match a bell curve with the same median and robust sd?
print('\nquantile   observed   bell curve (same median and robust sd)')
for percent in [0.5, 2.5, 10, 25, 50, 75, 90, 97.5, 99.5]:
    observed = np.percentile(relative_mistake, percent)
    bell = median + spread * norm.ppf(percent / 100)
    print('%6.1f%%   %8.3f   %8.3f' % (percent, observed, bell))
print('-> the lower half and the middle match a bell curve closely; only the upper tail runs away.')


# --- Step 4: the noise law  variance = a + (b * prediction)^2 -------------------------------
# Cut the clean slice into 10 groups by predicted time. In each group, measure the variance of the mistake.
groups = [part for _, part in clean.groupby(pd.qcut(clean['pred'], 10, labels=False))]
mean_pred = np.array([g['pred'].mean() for g in groups])
variance = np.array([robust_sd(g['res']) ** 2 for g in groups])

design = np.column_stack([np.ones(10), mean_pred ** 2])        # fit: variance = a * 1 + b2 * pred^2
(a, b_squared), *_ = np.linalg.lstsq(design, variance, rcond=None)
print('\nnoise law fit:  variance = %.2f + (%.3f * prediction)^2' % (a, np.sqrt(b_squared)))
print('   fixed part   = sqrt(%.2f) = %.2f minutes' % (a, np.sqrt(a)))
print('   relative part = %.1f%% of the trip time' % (100 * np.sqrt(b_squared)))


# --- Step 5: the implied floor --------------------------------------------------------------
# If the model were perfect, every order would still carry this noise. Average it over ALL orders.
floor_bell = np.sqrt(np.mean(a + b_squared * orders['pred'] ** 2))
floor_clean = rmse(clean['res'])
print('\nimplied floor (bell-curve noise only):        %.2f' % floor_bell)
print('RMSE of the clean slice (includes heavy tail): %.2f' % floor_clean)
print('our model on all orders:                       %.2f' % rmse(orders['res']))



# --- Step 6: where does the rest of the error sit? -----------------------------------------
# Split ALL orders into four mutually exclusive slices and see each slice's RMSE and share of the squared error.
is_cross = orders['cross_river'] == 1
is_confused = orders['rider_sig_rat_id'].isin(collided) & ~is_cross
is_storm = orders['storm'] & ~is_cross & ~is_confused
is_clean = ~is_cross & ~is_confused & ~is_storm
print('\nSlice                         rows    share   RMSE   share of squared error')
total = (orders['res'] ** 2).sum()
for name, mask in [('clean', is_clean), ('storm day only', is_storm), ('confused rider group', is_confused), ('crossing the river', is_cross)]:
    part = orders[mask]
    print('%-26s %7d  %5.1f%%  %5.2f   %5.1f%%' % (name, len(part), 100 * len(part) / len(orders), rmse(part['res']), 100 * (part['res'] ** 2).sum() / total))
print('\nSo the noise floor on clean orders is low. Most of our error sits in the three hard slices.')
print('Whether THAT part is noise or hidden information, we cannot tell: every fix we tried made it worse (see d2).')
