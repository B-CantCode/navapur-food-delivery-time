# Module: the models (what we use, and why)

Read this one first. It explains the whole pipeline as a ladder: each rung fixes a weakness of the one below.
The code for each rung is in `src/`; the stage number matches `run_all.py`.

## The score ladder (out-of-fold RMSE, lower is better)

| Rung | What it is | Stage | OOF RMSE |
|---|---|---|---|
| 0 | Baseline given by the organisers | - | 6.651 |
| 1 | Physics model (ALS), v5 | 3 | 5.991 |
| 2 | CatBoost learns the physics model's mistakes (v16 / v49) | 1, 3 | 5.18 to 5.21 |
| 3 | Hybrid: CatBoost + our own features + the physics guess | 2, 4, 5 | 5.03 (depth 6), 4.996 (depth 8) |
| 4 | Our six-model stack (trees + two neural nets) | 6 | 5.649 |
| 5 | Blend of the best of the above | 7 | 4.957 (nested CV) |

Public leaderboard for the submitted blend: 4.915.

"Out-of-fold" (OOF) means: split the train set in 5 parts; train on 4, predict the 5th; repeat. Every order is predicted by a model that never saw it, so the score is honest.

---

## Rung 1. The physics model (ALS): the idea

A delivery time is built from simple parts that add up:

```
minutes = restaurant time + drop-hub time
        + queue effect  x busy kitchen
        + item effect   x number of items
        + cash effect   x paid in cash
        + partner effect
        + road distance x pace x time-of-day factor x day factor
```

`pace` itself is a sum: vehicle pace + rider pace + (rider, rating) pace + (rider, rating, week of the 9-week cycle) pace.

**Why this works:** the data looks like it came from a simulator that added exactly such parts. If we copy its structure, we get most of the signal with very few numbers.

**ALS (alternating least squares):** we do not know any of the numbers, and each depends on the others. So: freeze everything except one part, fit that part, move to the next part, repeat 12 times. Each step is a simple average or a one-line regression.

**Why a "penalty" on small groups:** a restaurant with 3 orders cannot be trusted. Adding a constant to the bottom of the average pulls such groups towards zero. You will see numbers like `+ 3.0`, `+ 10.0`, `+ 100.0`, `+ 150.0`, `+ 250.0` in the code. They are these penalties: bigger means more pull.

**Where the code is:** `fit_physics_model` in `src/s3_v49_physics.py` (read it top to bottom: one numbered step per part).

**Weakness:** it is a straight sum, so it cannot learn interactions (for example "this bridge is slower at 7 pm for bicycles").

## Rung 2. Trees learn the mistakes

Mistake = real minutes − physics guess. A gradient-boosted tree model (CatBoost or LightGBM) learns to predict that mistake from all the features. Final guess = physics guess + predicted mistake.

**Why trees:** they find interactions and odd shapes automatically.
**Why on the mistake, not on the minutes:** the physics guess already carries the structure; the tree only needs to learn what is left. It also stops the tree wasting effort re-learning "distance matters".
**Why out-of-fold physics guesses:** if the physics model had seen the order it predicts, its guess would be too good and the tree would learn the wrong lesson (leakage).

CatBoost vs LightGBM: both are boosted trees. CatBoost uses balanced (symmetric) trees and more regularisation; it was the stronger one here.

## Rung 3. The hybrid (stages 2, 4, 5)

Same idea, with **our own features** added on top of the physics model's:
- kitchen queue counts (orders at the same restaurant in the last 15 / 30 minutes);
- the river route (which bridge, how long a detour);
- key averages (target encoding): for each restaurant, rider, drop hub and so on, the average minutes learned only from the training part of the fold (never from the order being predicted);
- pace per km averages;
- the 9-week cycle position.

Depth 6 gives 5.03 and depth 8 gives 4.996. Depth 10 was worse on fold 0 (5.0085 vs 4.9890) and we stopped it.

**Code:** `src/s_hybrid.py` (read the docstring at the top: four steps) and `src/features.py` (`Context`).

## Rung 4. The six-model stack (stage 6)

Six models, same features: LightGBM, XGBoost, CatBoost (on the square root of minutes), one CatBoost per partner, and two neural nets (one uses the key averages as numbers, one learns an "embedding" vector for each restaurant, rider and drop cell). A small ridge regression mixes their guesses.

**Why:** different model types make different mistakes, and mixing averages some of them out. Alone it scores 5.649, which is worse than the hybrid, but it adds variety to the final blend (weight about 10%).
**Why neural nets are weak here:** alone they scored 6.5 to 7.6. Trees are better at this kind of table data.

## Rung 5. The blend (stage 7)

We mix the best models with weights that are positive and sum to 1 (a "convex" blend), found with an optimiser (SLSQP). To check the weights are not overfit, we choose them on 4 parts and test on the 5th ("nested CV"). Result: 4.957.

Weights of the submitted blend (approximately): best depth-8 hybrid 0.44, the 9-week hybrid 0.26, the log-target CatBoost 0.16, our stack 0.10, small amounts of the rest.

**Why blend:** each model is slightly wrong in a different way. A careful blend gains 0.04 to 0.06 over the best single model. Cleverer blending schemes gained at most 0.01 more.

---

## Questions a judge could ask about the models

1. *Why not just a neural net?* Tried: 6.5 to 7.6 alone. Trees on engineered features are better on tabular data of this size (77k rows).
2. *What is leakage and how did you avoid it?* Using information from the answer when predicting. We build key averages and physics guesses only from the training part of each fold.
3. *Why learn the mistake instead of the minutes?* The physics model supplies the structure; trees learn what it cannot.
4. *What does ALS stand for and why alternate?* Alternating least squares; each part has a closed-form answer when the others are fixed.
5. *Why 5 folds?* A common balance: each model trains on 80% of the data, and we get 5 estimates of the error.
6. *Is the blend overfit?* We used nested CV: the weights are chosen on one part and scored on another. The blend's CV (4.957) agreed with the public leaderboard (4.915).
7. *What would you do with more time?* Try to explain the two hard slices (river crossings and confused rider groups); every extra model we tried there got worse out of fold.
8. *Which parts did you write and which came from a collaborator?* The physics model (stages 1 and 3) came from a collaborator's tool, which we rebuilt from raw data and checked score-for-score. The hybrid, the queue and river features, the six-model stack and the blend are ours. Say this plainly.
