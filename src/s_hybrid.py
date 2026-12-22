"""The "hybrid" model: a CatBoost that learns what the physics model got wrong.

Plan, in plain words
--------------------
1. An earlier stage already ran a physics-style model (ALS). It gives a first guess for every order.
   This file loads that guess (`oof_physics` for train rows, `pred_physics` for test rows).
2. We compute what it got wrong:  mistake = real minutes - first guess.
3. CatBoost learns to predict that mistake. It sees the physics features AND our own features
   (kitchen queue, river route, key averages, 9-week cycle).
4. Final prediction = first guess + predicted mistake.

We do this in 5 folds. Each fold trains on 4/5 of the train rows and predicts the other 1/5.
Those "out-of-fold" predictions are honest: the model never saw those rows while learning.

Run (from the repo root):
    python src/s_hybrid.py --base work/v49_features.npz --depth 6 --out work/hybrid2.npz
    (add  --extra work/v81_timeline_features.npz  to include the rider-timeline features)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold

from features import Context


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True, help='.npz file from the physics stage (features and first guesses)')
    parser.add_argument('--extra', default=None, help='optional .npz with more features: X_tl_tr and X_tl_te (the rider timeline)')
    parser.add_argument('--out', required=True, help='where to save the predictions (.npz)')
    parser.add_argument('--depth', type=int, default=6, help='depth of the CatBoost trees')
    parser.add_argument('--seed', type=int, default=1100, help='random seed; fold k uses seed + k')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--art', default='artifacts', help='folder with the river file')
    return parser.parse_args()


def rmse(a, b):
    """Root mean squared error: the score used by the competition (lower is better)."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


def load_physics_stage(path):
    """Read the file saved by the physics stage.

    Stage 1 and stage 3 name their feature matrices differently, so we accept both names.
    """
    saved = np.load(path)
    if 'X_tr' in saved.files:
        train_name, test_name = 'X_tr', 'X_te'
    else:
        train_name, test_name = 'X_all_tr', 'X_all_te'
    return saved[train_name], saved[test_name], saved['oof_als'], saved['pred_als']


def catboost_for_depth(depth, seed, threads):
    """The CatBoost settings. Deeper trees get more regularisation so they do not overfit."""
    if depth <= 6:
        l2_regularisation = 5.0
        share_of_columns = 1.0
    else:
        l2_regularisation = 10.0
        share_of_columns = 0.5      # each tree looks at a random half of the columns

    return CatBoostRegressor(
        iterations=8000,
        learning_rate=0.04,
        depth=depth,
        l2_leaf_reg=l2_regularisation,
        rsm=share_of_columns,
        thread_count=threads,
        random_seed=seed,
        verbose=0,
    )


def main():
    args = read_arguments()
    started = time.time()

    # Our own features (the same table for every fold).
    context = Context(os.path.join(args.art, 'river_fit3.npz'), use_week_cycle=True)
    train_rows = context.train_rows
    test_rows = context.test_rows
    n_train = len(train_rows)

    # The first guesses from the physics stage.
    physics_train, physics_test, oof_physics, pred_physics = load_physics_stage(args.base)
    assert physics_train.shape[0] == n_train and physics_test.shape[0] == len(test_rows)

    # Optional: put the rider-timeline columns next to the physics columns.
    if args.extra:
        extra = np.load(args.extra, allow_pickle=True)
        physics_train = np.hstack([physics_train, extra['X_tl_tr']])
        physics_test = np.hstack([physics_test, extra['X_tl_te']])

    real_minutes = context.y[train_rows]
    mistake = real_minutes - oof_physics            # what CatBoost has to learn

    oof_prediction = np.zeros(n_train)
    test_prediction = np.zeros(len(test_rows))

    folds = KFold(5, shuffle=True, random_state=42).split(np.arange(n_train))
    for fold, (learn_part, check_part) in enumerate(folds):
        learn_rows = train_rows[learn_part]         # row numbers in the big table
        check_rows = train_rows[check_part]
        score_rows = np.r_[check_rows, test_rows]   # rows we predict: the check part and the test rows

        # Key averages, learned only from the learn rows (so the check rows stay honest).
        key_learn, key_score = context.key_encodings(learn_rows, score_rows)
        pace_learn, pace_score = context.pace_encodings(learn_rows, score_rows)

        # Our features + key averages for every row, then put the physics features in front.
        ours_learn = pd.concat([context.X.loc[learn_rows], key_learn, pace_learn], axis=1)
        ours_score = pd.concat([context.X.loc[score_rows], key_score, pace_score], axis=1)
        learn_matrix = np.hstack([physics_train[learn_part], ours_learn.values.astype(np.float32)])
        score_matrix = np.hstack([
            np.vstack([physics_train[check_part], physics_test]),
            ours_score.values.astype(np.float32),
        ])
        n_check = len(check_rows)

        # Train. The check part is used to stop early, once it stops getting better.
        model = catboost_for_depth(args.depth, args.seed + fold, args.threads)
        model.fit(learn_matrix, mistake[learn_part],
                  eval_set=(score_matrix[:n_check], mistake[check_part]),
                  early_stopping_rounds=200, verbose=False)

        # Final prediction = physics guess + predicted mistake.
        oof_prediction[check_part] = oof_physics[check_part] + model.predict(score_matrix[:n_check])
        test_prediction += (pred_physics + model.predict(score_matrix[n_check:])) / 5     # average of 5 folds

        print('fold %d | %.0fs | %d trees, %d features | RMSE %.4f' % (
            fold, time.time() - started, model.get_best_iteration(), learn_matrix.shape[1],
            rmse(real_minutes[check_part], oof_prediction[check_part])), flush=True)

    print('HYBRID out-of-fold RMSE %.4f' % rmse(real_minutes, oof_prediction))
    np.savez(args.out, oof=oof_prediction, pred=test_prediction)


if __name__ == '__main__':
    main()
