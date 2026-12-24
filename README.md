# A rider's day in Navapur: reverse-engineering a delivery-time simulator

AI Confluence 2026 (IIT Guwahati), "Navapur Food Delivery Time". Team **Tung**.
Task: predict `delivery_minutes` for 33,061 orders from 77,382 past orders. Score: RMSE (lower is better).

| | RMSE |
|---|---|
| Predict the same average for every order (what the sample file does) | about 18.5 |
| Our physics model alone | 5.991 |
| Hybrid with our own key averages + rider timeline (depth 8), out-of-fold | 4.930 |
| Hybrid with CatBoost's own categorical handling + rider timeline (the main model), out-of-fold | 4.729 |
| Final blend, out-of-fold (nested CV) | 4.723 |
| Final blend, public leaderboard | 4.798 |

Everything here rebuilds from `train.csv` and `test.csv` only: no external data, no hand-labelling, no cached results.
`python run_all.py` runs the 5 stages of the final pipeline (the main model alone takes about 3.5 hours on 8 CPU threads). A notebook that does the same is in `notebook/`. An earlier version of the pipeline (our own key averages, blend 4.866 public) was rebuilt from scratch and reproduced its submitted file exactly; the categorical version was run end to end on Kaggle (about 3 hours): main model 4.7298 out of fold (4.7289 on our machine), blend nested-CV 4.7239 (4.7230), weights 0.067 / 0.907 / 0.026. The Kaggle prediction file is not byte-identical to our local one (rmse 0.27 between the two files, because CatBoost's tree counts depend on the thread setup). The Kaggle-made file scored 4.80171 on the public leaderboard (our local file: 4.79838). A second full Kaggle run (a fresh clone of this repository, same notebook) produced a `submission.csv` byte-identical to the first Kaggle run, so the notebook reproduces its own file exactly.

---

## The story: one rider's day

The data is almost certainly a simulator. Every discovery below came from asking what a real rider's day looks like and then checking whether the data agrees. The full evidence (every number, every dropped idea) is in [FINDINGS.md](FINDINGS.md).

### 6:00 am. Three apps, three clocks
A rider works for three delivery partners. Each writes the time differently (`28-01-2027 10:55`, `2027-01-28 10:55:20`, `2027-01-28T05:25:20Z`). Partner C's times are UTC: after adding 5 h 30 min, its "slow" hours line up with everyone else's rush hours and its 11 to 12 extra minutes disappear. Twelve spellings of vehicle collapse to four, eleven spellings of payment to four.

### 8:00 am. Restaurants and riders
GPS points of the same restaurant are never identical, but points within about 50 m with the same cuisine form tight blobs: about 545 restaurants, each with its own preparation time. There are no rider ids, so we fingerprint riders by partner, vehicle, age and rating: about 300 riders.

### 9:30 am. The kitchen queue
A restaurant is slower when orders arrive close together. A queue that fades with time (every earlier order counts 1, but less and less) predicts the wait best.

### 11:00 am. The hidden river
Some trips are far longer than the straight line. Mapping the errors reveals a line nobody crosses freely: a **river with three bridges**. About 14.4% of trips cross it, and the route is restaurant, bridge, drop. Using the road distance was our biggest single jump.

### 1:00 pm. Storm days
On 19 of 120 days everybody is slower, in every area and for every vehicle by a similar ratio (1.26 to 1.34). A per-day factor in the model finds them.

### 6:30 pm. The same address, again
Some drop-off places cost extra whoever the rider is: about 3,693 drop hubs (drops within 40 m), and about 10% to 20% of the hubs we can measure add roughly 5 to 10 minutes (after shrinking toward zero).

### 9:00 pm. The nine-week rating cycle
A rider's rating repeats on a 63-day cycle. Adding the position in the cycle improved every cross-validation fold.

### Late evening. A rider can only do one order at a time
Line up one rider's orders in time. The gap to the previous and next order, and how far the rider had to ride from the last drop to this restaurant, say how long a delivery can have taken. These "timeline" features use only the inputs of train and test orders (never the target) and gave a further gain.

### Night. What is left
On ordinary orders (56% of rows: no river crossing, no shared rider fingerprint, no storm day) the error of our older model was 3.69 and that of the categorical model is 3.49. The rest sits in hard slices: river crossings (7.29 down to 6.74) and rider fingerprints shared by several riders (9.16 down to 8.85). Separate add-on models tried on those slices got worse out of fold (`analysis/d2_error_budget.py`, run on the older model), but the categorical main model improved every slice, so part of the "hard" error was recoverable. A floor measured from one model's residuals moves when the model improves (the clean-slice error went below the 3.87 "bell-curve floor" we had computed from the older model), so we do not claim to know the true noise floor.

---

## How the prediction is built

```
physics model (ALS)  ->  CatBoost learns its mistakes, with the keys as categories
                         (our features + rider timeline features)
                                         |
        our six-model stack, log-target CatBoost ->  convex blend  ->  submission.csv
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `src/s3_v49_physics.py` | physics model (ALS, river v4) and boosted trees (the log-target CatBoost is used in the blend) |
| 2 | `src/s6_stack_v6.py` | six-model stack: LightGBM, XGBoost, CatBoost, per-partner CatBoost, two neural nets (GPU) |
| 3 | `src/s_timeline.py` | rider timeline features |
| 4 | `src/s_hybrid_cat.py` | the main model: CatBoost learns the physics model's mistakes, with the keys given as categories |
| 5 | `src/s7_blend.py` | convex blend, weights checked with nested cross-validation |

`python run_all.py --with-older` also runs the earlier models (`s1_v16_gemini.py`, `s_hybrid.py`: hybrids with our own key averages). They scored 4.93 to 5.03 and get weight 0 in the final blend, but the analysis scripts read one of them.

Shared code: `src/dataset.py` (loading and cleaning), `src/features.py` (queue, river, key averages).

## Reproduce

```
python run_all.py            # the 5 stages, several hours; a GPU is used only for the two small neural nets
python run_all.py --start 4  # resume from a stage (earlier outputs are kept in work/)
```
Put `train.csv`, `test.csv`, `sample_submission.csv` in `data/` first. Libraries: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, torch.

## Evidence scripts (`analysis/`)
Run after `python run_all.py --with-older`: `d1_noise.py` (where the error sits), `d2_error_budget.py` (the hard slices and why our fixes failed), `d3_hypotheses.py` (storm, order value, cash and items tests). `m1_data.py` is a first look at the data.

## Credits and honest notes
- AI assistants were used throughout (allowed by the rules). The physics-model stages (`s1`, `s3`) and the first version of the timeline idea (`s_timeline.py`) came from a collaborator's AI-built scripts; we rebuilt them from raw data, checked them number for number, and rewrote parts in plainer style. The hybrids, the queue, river and key-average features, the stack, the blend and the analysis are ours.
- Neural nets and boosted trees use fixed seeds, but GPU kernels are not fully deterministic, so a rerun can differ by a few hundredths.
- Out-of-fold scores matched the public leaderboard within about 0.04 until the categorical model. For that model the out-of-fold blend (4.723) is about 0.075 better than the public score (4.798): the gain over the previous best is real (4.866 to 4.798) but smaller than the out-of-fold estimate suggested.
