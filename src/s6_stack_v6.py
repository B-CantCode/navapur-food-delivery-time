"""Our own "stack": six different models, combined by a small linear model.

The six models (all see the same features)
    lgb      LightGBM
    xgb      XGBoost
    cat      CatBoost (on the square root of the minutes)
    cat_pp   three CatBoosts, one per partner
    nn_te    a neural net that uses the key averages as numbers
    nn_emb   a neural net that learns an embedding (a small vector) for restaurant, rider, ...

How the stack is made
    1. For each of 5 folds: train the six models on 4/5 of the rows, predict the other 1/5.
       That gives six "out-of-fold" guesses for every train row.
    2. A ridge regression learns how to mix the six guesses (plus two partner flags).
    3. For the test rows we train the six models on ALL train rows and mix their guesses.

Run (from the repo root):  python src/s6_stack_v6.py
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

from features import Context

torch.set_num_threads(4)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

MODEL_NAMES = ['lgb', 'xgb', 'cat', 'cat_pp', 'nn_te', 'nn_emb']
CATEGORY_COLUMNS = ('cuisine', 'pay', 'veh', 'p')      # numbers that are really labels


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------------------
# The neural net
# ---------------------------------------------------------------------------
class DeliveryNet(nn.Module):
    """A small network: embeddings for the categories + the numeric features -> 3 hidden layers -> 1 number."""

    def __init__(self, n_numeric, use_embeddings, category_sizes):
        super().__init__()

        # How long the vector for each category is.
        if use_embeddings:
            vector_sizes = {'rc': 16, 'rider': 8, 'dcell': 12, 'cu': 4, 'veh': 4, 'pay': 2, 'p': 3}
        else:
            vector_sizes = {'cu': 4, 'veh': 4, 'pay': 2, 'p': 3}

        self.embeddings = nn.ModuleDict(
            {name: nn.Embedding(category_sizes[name], size) for name, size in vector_sizes.items()})
        n_inputs = n_numeric + sum(vector_sizes.values())

        self.layers = nn.Sequential(
            nn.Linear(n_inputs, 256), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, numbers, categories):
        vectors = [self.embeddings[name](categories[name]) for name in self.embeddings]
        everything = torch.cat([numbers] + vectors, 1)
        return self.layers(everything).squeeze(1)


def train_net(context, category_ids, category_sizes, numbers_learn, numbers_score, learn_rows, score_rows,
              use_embeddings, epochs=30, seed=0):
    """Train one net on `learn_rows` and return its predictions (in minutes) for `score_rows`."""
    torch.manual_seed(seed)

    # Put every numeric column on the same scale (mean 0, spread 1). Missing values become 0.
    mean = numbers_learn.mean()
    spread = numbers_learn.std() + 1e-6
    learn_x = torch.tensor(((numbers_learn - mean) / spread).fillna(0).values, dtype=torch.float32).to(DEVICE)
    score_x = torch.tensor(((numbers_score - mean) / spread).fillna(0).values, dtype=torch.float32).to(DEVICE)

    names = ('rc', 'rider', 'dcell', 'cu', 'veh', 'pay', 'p')
    learn_cats = {n: torch.tensor(category_ids[n][learn_rows].astype(np.int64)).to(DEVICE) for n in names}
    score_cats = {n: torch.tensor(category_ids[n][score_rows].astype(np.int64)).to(DEVICE) for n in names}

    # The net learns the square root of the minutes (it makes the big values less dominant).
    target = torch.tensor(np.sqrt(context.y[learn_rows]), dtype=torch.float32).to(DEVICE)

    net = DeliveryNet(learn_x.shape[1], use_embeddings, category_sizes).to(DEVICE)
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    batch_size = 512
    steps_per_epoch = (len(learn_rows) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=4e-3, total_steps=epochs * steps_per_epoch)

    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(learn_rows), device=DEVICE)       # shuffle the rows every epoch
        for start in range(0, len(learn_rows), batch_size):
            batch = order[start:start + batch_size]
            optimiser.zero_grad()
            guess = net(learn_x[batch], {n: v[batch] for n, v in learn_cats.items()})
            loss = ((guess - target[batch]) ** 2).mean()
            loss.backward()
            optimiser.step()
            schedule.step()

    net.eval()
    with torch.no_grad():
        return net(score_x, score_cats).cpu().numpy() ** 2           # square it: back to minutes


# ---------------------------------------------------------------------------
# The six models
# ---------------------------------------------------------------------------
def fit_all_models(context, nets, learn_rows, score_rows, features_learn, features_score):
    """Train the six models on `learn_rows`. Returns a dict {model name: minutes for score_rows}."""
    minutes = context.y[learn_rows]
    guesses = {}

    guesses['lgb'] = lgb.LGBMRegressor(
        n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1, random_state=0, n_jobs=8,
    ).fit(features_learn, minutes).predict(features_score)

    guesses['xgb'] = xgb.XGBRegressor(
        n_estimators=700, learning_rate=0.03, max_depth=6, min_child_weight=20, subsample=0.8,
        colsample_bytree=0.7, reg_lambda=5, tree_method='hist', n_jobs=8, random_state=0,
    ).fit(features_learn, minutes).predict(features_score)

    guesses['cat'] = CatBoostRegressor(
        iterations=1200, learning_rate=0.06, depth=7, l2_leaf_reg=5, verbose=0, thread_count=8, random_seed=0,
    ).fit(features_learn, np.sqrt(minutes)).predict(features_score) ** 2

    # One CatBoost per partner (the three partners behave differently).
    partner = context.df.partner.values
    partner_learn = partner[learn_rows]
    partner_score = partner[score_rows]
    per_partner = np.zeros(len(score_rows))
    for p in range(3):
        model = CatBoostRegressor(
            iterations=1000, learning_rate=0.06, depth=7, l2_leaf_reg=5, verbose=0, thread_count=8, random_seed=0)
        model.fit(features_learn[partner_learn == p], np.sqrt(minutes[partner_learn == p]))
        per_partner[partner_score == p] = model.predict(features_score[partner_score == p]) ** 2
    guesses['cat_pp'] = per_partner

    # Net 1: numeric features only (no category columns).
    numeric_columns = [c for c in features_learn.columns if c not in CATEGORY_COLUMNS]
    guesses['nn_te'] = train_net(
        context, nets['category_ids'], nets['category_sizes'],
        features_learn[numeric_columns], features_score[numeric_columns], learn_rows, score_rows, use_embeddings=False)

    # Net 2: basic numeric columns + learned embeddings for restaurant, rider, drop cell, ...
    numeric_columns = nets['numeric_columns']
    guesses['nn_emb'] = train_net(
        context, nets['category_ids'], nets['category_sizes'],
        context.X.loc[learn_rows, numeric_columns], context.X.loc[score_rows, numeric_columns],
        learn_rows, score_rows, use_embeddings=True)
    return guesses


def prepare_net_inputs(context):
    """Whole-table ids used by the embeddings, and the list of numeric columns for the second net."""
    df = context.df
    drop_cell = KMeans(1200, n_init=1, random_state=0).fit_predict(df[['drop_lat', 'drop_lon']].values)
    category_ids = {
        'rc': pd.factorize(df.rcu)[0],
        'rider': pd.factorize(df.rider)[0],
        'dcell': drop_cell,
        'cu': context.X.cuisine.values,
        'veh': context.X.veh.values,
        'pay': context.X.pay.values,
        'p': df.partner.values,
    }
    category_sizes = {name: int(ids.max()) + 1 for name, ids in category_ids.items()}
    numeric_columns = [c for c in context.X.columns if c not in CATEGORY_COLUMNS]
    return {'category_ids': category_ids, 'category_sizes': category_sizes, 'numeric_columns': numeric_columns}


def features_for(context, fit_rows, apply_rows):
    """Our features + key averages + pace averages, for the rows we learn from and the rows we predict."""
    key_fit, key_apply = context.key_encodings(fit_rows, apply_rows)
    pace_fit, pace_apply = context.pace_encodings(fit_rows, apply_rows)
    fit_table = pd.concat([context.X.loc[fit_rows], pd.concat([key_fit, pace_fit], axis=1)], axis=1)
    apply_table = pd.concat([context.X.loc[apply_rows], pd.concat([key_apply, pace_apply], axis=1)], axis=1)
    return fit_table, apply_table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    started = time.time()
    context = Context('artifacts/river_fit3.npz', use_week_cycle=False)
    train_rows, test_rows = context.train_rows, context.test_rows
    real_minutes = context.y[train_rows]
    nets = prepare_net_inputs(context)

    # --- Step 1: out-of-fold guesses of the six models.
    out_of_fold = np.zeros((len(train_rows), len(MODEL_NAMES)))
    for fold, (learn_part, check_part) in enumerate(KFold(5, shuffle=True, random_state=0).split(train_rows)):
        learn_rows, check_rows = train_rows[learn_part], train_rows[check_part]
        table_learn, table_check = features_for(context, learn_rows, check_rows)
        guesses = fit_all_models(context, nets, learn_rows, check_rows, table_learn, table_check)
        for column, name in enumerate(MODEL_NAMES):
            out_of_fold[check_part, column] = guesses[name]
        print('fold', fold, {n: round(rmse(guesses[n], context.y[check_rows]), 3) for n in MODEL_NAMES},
              round(time.time() - started), flush=True)

    np.save('work/v6_oof_models.npy', out_of_fold)
    print('OOF RMSE per model:', {n: round(rmse(out_of_fold[:, i], real_minutes), 3) for i, n in enumerate(MODEL_NAMES)})

    # --- Step 2: learn how to mix the six guesses (two extra columns say which partner it was).
    partner = context.df.partner.values
    flags_train = np.c_[partner[train_rows] == 0, partner[train_rows] == 1].astype(float)
    flags_test = np.c_[partner[test_rows] == 0, partner[test_rows] == 1].astype(float)
    mixer_input = np.c_[out_of_fold, flags_train]

    mixer = RidgeCV(alphas=[0.1, 1, 10, 100])
    honest_mix = cross_val_predict(mixer, mixer_input, real_minutes, cv=KFold(5, shuffle=True, random_state=3))
    print('stack out-of-fold RMSE (nested): %.3f' % rmse(honest_mix, real_minutes))
    mixer.fit(mixer_input, real_minutes)
    print('mixing weights:', dict(zip(MODEL_NAMES + ['is_A', 'is_B'], np.round(mixer.coef_, 3))))

    # --- Step 3: train the six models on ALL train rows and mix their guesses for the test rows.
    table_train, table_test = features_for(context, train_rows, test_rows)
    guesses = fit_all_models(context, nets, train_rows, test_rows, table_train, table_test)
    test_inputs = np.c_[np.c_[[guesses[n] for n in MODEL_NAMES]].T, flags_test]
    test_prediction = np.clip(mixer.predict(test_inputs), 5, None)

    np.savez('work/v6.npz', oof=honest_mix, pred=test_prediction)
    print('rows', len(test_prediction), '| nan', int(np.isnan(test_prediction).sum()),
          '| mean %.2f' % test_prediction.mean(), '| done in', round(time.time() - started), 's')


if __name__ == '__main__':
    main()
