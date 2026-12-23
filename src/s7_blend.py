"""Final stage: blend the best models into one prediction (and write submission.csv).

Why blend?  Each model is wrong in a slightly different way. A weighted average of their predictions
is usually better than the best single one.

How the weights are found
-------------------------
We want weights that are never negative and add up to 1 (a "convex" blend), chosen to make the
out-of-fold RMSE as small as possible. An optimiser (SLSQP) does the search.

How we check the weights are not overfit ("nested" cross-validation)
--------------------------------------------------------------------
  1. Cut the train rows into 5 parts.
  2. Find the weights using 4 parts only.
  3. Use those weights on the 5th part, which they have never seen.
  4. Repeat for every part. The RMSE of all these honest predictions is the "nested CV" score.

Run (from the repo root, after the other stages):  python src/s7_blend.py   (add --include-older to blend the older models too)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold

# Every model we blend: (name, file). Each file holds 'oof' (train predictions) and 'pred' (test predictions).
# The final blend uses these two, plus the log-target CatBoost from stage 1 (added in main()).
MODEL_FILES = [
    ('our_v6', 'work/v6.npz'),                   # stage 2: our six-model stack
    ('hybrid_cat', 'work/hybrid_cat.npz'),       # stage 4: hybrid with CatBoost categorical columns (the main model)
]

# The older models. With --include-older they are blended too (in the final blend their weight was 0).
OLDER_MODEL_FILES = [
    ('hybrid_w9', 'work/hybrid_w9.npz'),         # hybrid on the v16 base, with the 9-week cycle
    ('hybrid2', 'work/hybrid2.npz'),             # hybrid on the v49 base, depth 6
    ('hybrid_cb8', 'work/hybrid_cb8.npz'),       # hybrid on the v49 base, depth 8
    ('hybrid_tl', 'work/hybrid_tl.npz'),         # hybrid plus rider-timeline features, depth 6
    ('hybrid_tl8', 'work/hybrid_tl8.npz'),       # hybrid plus rider-timeline features, depth 8
]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def find_weights(predictions, target):
    """Weights >= 0 that sum to 1 and minimise the RMSE of the blended predictions."""
    n_models = predictions.shape[1]
    start = np.ones(n_models) / n_models                      # begin with equal weights
    result = minimize(
        lambda w: rmse(predictions @ w, target),
        start,
        bounds=[(0, 1)] * n_models,
        constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
    )
    return result.x


def main():
    minutes = pd.read_csv('data/train.csv')['delivery_minutes'].values
    test_ids = pd.read_csv('data/sample_submission.csv')['id'].values

    parser = argparse.ArgumentParser()
    parser.add_argument('--include-older', action='store_true', help='also blend the older hybrid models')
    args = parser.parse_args()
    model_files = (OLDER_MODEL_FILES + MODEL_FILES) if args.include_older else MODEL_FILES

    # Collect every model's out-of-fold and test predictions.
    models = {}
    for name, path in model_files:
        saved = np.load(path)
        models[name] = (saved['oof'], saved['pred'])

    # The log-target CatBoost (stage 3) predicts a little too low on average, so we shift it up by the mean error.
    stage3 = np.load('work/v49_models.npz')
    shift = float(np.mean(minutes - stage3['oof_cb6_log']))
    models['v49_cb6_log'] = (stage3['oof_cb6_log'] + shift, stage3['pred_cb6_log'] + shift)
    print('mean shift added to the log-target model: %.3f' % shift)

    names = list(models)
    oof_matrix = np.column_stack([models[n][0] for n in names])       # rows = train orders, columns = models
    test_matrix = np.column_stack([models[n][1] for n in names])
    for n in names:
        print('%-12s out-of-fold RMSE %.4f' % (n, rmse(models[n][0], minutes)))

    # Honest score: weights from 4 parts, tested on the 5th.
    honest = np.zeros(len(minutes))
    for learn, check in KFold(5, shuffle=True, random_state=1).split(minutes):
        weights = find_weights(oof_matrix[learn], minutes[learn])
        honest[check] = oof_matrix[check] @ weights

    # Final weights: use all the train rows.
    weights = find_weights(oof_matrix, minutes)
    print('weights:', {n: round(float(w), 3) for n, w in zip(names, weights)})
    print('blend OOF %.4f | nested-CV %.4f' % (rmse(oof_matrix @ weights, minutes), rmse(honest, minutes)))

    prediction = np.clip(test_matrix @ weights, 6, 200)               # delivery times are between 6 and 200 minutes
    pd.DataFrame({'id': test_ids, 'delivery_minutes': prediction}).to_csv('submission.csv', index=False)
    print('wrote submission.csv with', len(prediction), 'rows')


if __name__ == '__main__':
    main()
