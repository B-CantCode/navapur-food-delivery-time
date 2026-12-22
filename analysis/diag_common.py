"""Shared helper for the discovery scripts d1, d2 and d3.

It loads, for every TRAIN order:
  - the feature table made by stage 3 (work/v49_features.npz)
  - the real delivery minutes
  - the out-of-fold prediction of the best single model (work/hybrid_cb8.npz)
  - the residual = real minutes - out-of-fold prediction

"Out-of-fold" means the model never saw that order while learning, so the residual is an honest mistake.

Run the scripts from the repo root, after stages 3 and 5 of run_all.py have finished:
    python analysis/d1_noise.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from s3_v49_physics import FEATURE_COLUMNS, PHYSICS_PART_NAMES      # noqa: E402  (the column names)

# The number we gave each vehicle in stage 3.
VEHICLE_NAMES = {0: 'e-scooter', 1: 'motorcycle', 2: 'bicycle', 3: 'scooter'}


def load_orders(prediction_file='work/hybrid_cb8.npz'):
    """Return a table with one row per train order, plus columns y (minutes), pred and res (residual)."""
    saved = np.load('work/v49_features.npz')
    names = FEATURE_COLUMNS + PHYSICS_PART_NAMES + ['als_pred', 'als_trav']
    table = pd.DataFrame(saved['X_tr'], columns=names)

    table['y'] = pd.read_csv('data/train.csv')['delivery_minutes'].values
    table['pred'] = np.load(prediction_file)['oof']
    table['res'] = table['y'] - table['pred']
    return table


def rmse(values):
    return float(np.sqrt(np.mean(np.asarray(values) ** 2)))


def robust_sd(values):
    """Spread that ignores a few wild values: (75th - 25th percentile) / 1.349. Equals the sd for a bell curve."""
    q25, q75 = np.percentile(values, [25, 75])
    return (q75 - q25) / 1.349


def collided_rider_groups(orders):
    """Rider fingerprints that look like several riders mixed together: many orders and a big error."""
    by_group = orders.groupby('rider_sig_rat_id')['res'].agg(['count', rmse])
    return by_group[(by_group['count'] >= 50) & (by_group['rmse'] >= 7)].index
