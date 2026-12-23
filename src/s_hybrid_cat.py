"""The final model: the hybrid, with CatBoost's own handling of categorical columns.

What is different from s_hybrid.py
----------------------------------
s_hybrid.py turns every key (restaurant, drop hub, rider, day, ...) into a number ourselves: the average
delivery time of that key, calculated without leaking (see features.py, encode_out_of_fold).
Here we do NOT do that. We give CatBoost the keys as plain labels (cat_features) and let it do two things
better than our single-key averages:
  1. It calculates ordered target statistics itself: for each row it only uses the rows that come before it
     in a random order, so a row never sees its own delivery time.
  2. It builds combinations of keys automatically (for example rider x restaurant x hour) and encodes those too.
Our own "pace" averages are kept, because CatBoost cannot encode a pace target.

Everything else is the same as s_hybrid.py: CatBoost learns the mistake of the physics model, in 5 folds,
and the final guess is physics guess + predicted mistake.

Measured: out-of-fold RMSE 4.7289 (the same model with our own key averages: 4.9537). Public leaderboard 4.798 for the blend.
It is slow: about 3.5 hours on 8 CPU threads, because of the many categorical combinations.

Run (from the repo root):
    python src/s_hybrid_cat.py --base work/v49_features.npz --extra work/v81_timeline_features.npz \
        --depth 6 --seed 1100 --out work/hybrid_cat.npz

Options used only for quick comparisons (not for the final model):
    --only-fold 0      run one fold and stop
    --lr 0.1           learn faster (fewer trees, less accurate, good enough to compare variants)
    --extra-cats time  also give hour and day of the week as categories (or: river)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from features import Context
from s_hybrid import catboost_for_depth, load_physics_stage, rmse


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True, help='.npz file from the physics stage (features and first guesses)')
    parser.add_argument('--extra', default=None, help='optional .npz with the rider-timeline features')
    parser.add_argument('--out', required=True, help='where to save the predictions (.npz)')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--seed', type=int, default=1100, help='fold k uses seed + k')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--art', default='artifacts', help='folder with the river file')
    parser.add_argument('--lr', type=float, default=0.04, help='CatBoost learning rate')
    parser.add_argument('--only-fold', type=int, default=None, help='run only this fold (for quick comparisons)')
    parser.add_argument('--extra-cats', default='', help='comma list: time, river')
    return parser.parse_args()


def categorical_columns(context, extra_cats):
    """The keys as plain labels, one column each. Returns a table of whole numbers (a label for each distinct key)."""
    columns = {name: context.df[name].values for name in context.keys}
    wanted = [name for name in extra_cats.split(',') if name]
    if 'time' in wanted:
        columns['hour_c'] = context.df.time.dt.hour.values
        columns['dow_c'] = context.df.time.dt.dayofweek.values
    if 'river' in wanted:
        columns['bridge_c'] = context.X['river_bridge'].values
        columns['cross_c'] = context.X['river_cross'].values
    labels = pd.DataFrame({name: pd.factorize(values)[0] for name, values in columns.items()}, index=context.df.index)
    return labels


def main():
    args = read_arguments()
    started = time.time()

    context = Context(os.path.join(args.art, 'river_fit3.npz'), use_week_cycle=True)
    train_rows = context.train_rows
    test_rows = context.test_rows
    n_train = len(train_rows)

    # The first guesses from the physics stage, and (optionally) the rider-timeline columns.
    physics_train, physics_test, oof_physics, pred_physics = load_physics_stage(args.base)
    assert physics_train.shape[0] == n_train and physics_test.shape[0] == len(test_rows)
    if args.extra:
        extra = np.load(args.extra, allow_pickle=True)
        physics_train = np.hstack([physics_train, extra['X_tl_tr']])
        physics_test = np.hstack([physics_test, extra['X_tl_te']])

    labels = categorical_columns(context, args.extra_cats)
    category_names = list(labels.columns)
    print('categorical columns:', len(category_names), category_names, flush=True)

    real_minutes = context.y[train_rows]
    mistake = real_minutes - oof_physics            # what CatBoost has to learn

    oof_prediction = np.zeros(n_train)
    test_prediction = np.zeros(len(test_rows))
    folds_done = []

    folds = KFold(5, shuffle=True, random_state=42).split(np.arange(n_train))
    for fold, (learn_part, check_part) in enumerate(folds):
        if args.only_fold is not None and fold != args.only_fold:
            continue
        learn_rows = train_rows[learn_part]         # row numbers in the big table
        check_rows = train_rows[check_part]
        score_rows = np.r_[check_rows, test_rows]   # rows we predict: the check part and the test rows

        # Our own pace averages (learned from the learn rows only), next to our other numeric features.
        pace_learn, pace_score = context.pace_encodings(learn_rows, score_rows)
        ours_learn = pd.concat([context.X.loc[learn_rows], pace_learn], axis=1)
        ours_score = pd.concat([context.X.loc[score_rows], pace_score], axis=1)
        learn_numbers = np.hstack([physics_train[learn_part], ours_learn.values.astype(np.float32)])
        score_numbers = np.hstack([np.vstack([physics_train[check_part], physics_test]),
                                   ours_score.values.astype(np.float32)])
        number_names = ['f%d' % i for i in range(learn_numbers.shape[1])]
        learn_matrix = pd.concat([pd.DataFrame(learn_numbers, columns=number_names),
                                  labels.loc[learn_rows].reset_index(drop=True)], axis=1)
        score_matrix = pd.concat([pd.DataFrame(score_numbers, columns=number_names),
                                  labels.loc[score_rows].reset_index(drop=True)], axis=1)
        n_check = len(check_rows)

        # Train. The check part is used to stop early, once it stops getting better.
        model = catboost_for_depth(args.depth, args.seed + fold, args.threads)
        model.set_params(learning_rate=args.lr)
        model.fit(learn_matrix, mistake[learn_part], cat_features=category_names,
                  eval_set=(score_matrix.iloc[:n_check], mistake[check_part]),
                  early_stopping_rounds=200, verbose=False)

        # Final prediction = physics guess + predicted mistake.
        oof_prediction[check_part] = oof_physics[check_part] + model.predict(score_matrix.iloc[:n_check])
        test_prediction += (pred_physics + model.predict(score_matrix.iloc[n_check:])) / 5     # average of 5 folds
        folds_done.append(fold)

        print('fold %d | %.0fs | %d trees, %d features | RMSE %.4f' % (
            fold, time.time() - started, model.get_best_iteration(), learn_matrix.shape[1],
            rmse(real_minutes[check_part], oof_prediction[check_part])), flush=True)

    if len(folds_done) == 5:
        print('HYBRID out-of-fold RMSE %.4f' % rmse(real_minutes, oof_prediction))
        np.savez(args.out, oof=oof_prediction, pred=test_prediction)
    else:
        print('partial run (folds %s): nothing saved' % folds_done)


if __name__ == '__main__':
    main()
