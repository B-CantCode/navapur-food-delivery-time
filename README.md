# A rider's day in Navapur: reverse-engineering a delivery-time simulator

AI Confluence 2026 (IIT Guwahati), "Navapur Food Delivery Time". Team **Tung**.
Task: predict `delivery_minutes` for 33,061 orders from 77,382 past orders. Score: RMSE (lower is better).

| | RMSE |
|---|---|
| Predict the same average for every order (what the sample file does) | about 18.5 |
| Our physics model alone | 5.991 |
| Best single model (hybrid + rider timeline, depth 8), out-of-fold | 4.930 |
| Final blend, out-of-fold (nested CV) | 4.897 |
| Final blend, public leaderboard | 4.866 |

Everything here rebuilds from `train.csv` and `test.csv` only: no external data, no hand-labelling, no cached results.
`python run_all.py` runs every stage (about 3 hours on 8 CPU threads; a clean rebuild reproduced our submitted file exactly). A notebook that does the same is in `notebook/`.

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
On ordinary orders (56% of rows) our error is already 3.69. The rest sits in three hard slices: river crossings, rider fingerprints shared by several riders, and storm days. Every extra model we tried there got worse out of fold, so we left them out (see `analysis/d2_error_budget.py`). We do not claim to know the true noise floor.

---

## How the prediction is built

```
physics model (ALS)  ->  boosted trees learn its mistakes  ->  hybrids with our own features
                                                               + rider timeline features
                                                                        |
                          our six-model stack  ---------------->  convex blend  ->  submission.csv
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `src/s1_v16_gemini.py` | physics model v16 (river v3) and CatBoost |
| 2 | `src/s_hybrid.py` | hybrid on the v16 base, with the 9-week cycle |
| 3 | `src/s3_v49_physics.py` | physics model v5 (river v4) and boosted trees |
| 4, 5 | `src/s_hybrid.py` | hybrids on the v49 base (depth 6 and 8) |
| 6 | `src/s6_stack_v6.py` | six-model stack: LightGBM, XGBoost, CatBoost, per-partner CatBoost, two neural nets (GPU) |
| 7 | `src/s_timeline.py` | rider timeline features |
| 8, 9 | `src/s_hybrid.py --extra ...` | hybrids with timeline features (depth 6 and 8) |
| 10 | `src/s7_blend.py` | convex blend, weights checked with nested cross-validation |

Shared code: `src/dataset.py` (loading and cleaning), `src/features.py` (queue, river, key averages).

## Reproduce

```
python run_all.py            # all stages, a few hours; a GPU is used only for the two small neural nets
python run_all.py --start 6  # resume from a stage (earlier outputs are kept in work/)
```
Put `train.csv`, `test.csv`, `sample_submission.csv` in `data/` first. Libraries: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, torch.

## Evidence scripts (`analysis/`)
Run after stages 3 and 5: `d1_noise.py` (where the error sits), `d2_error_budget.py` (the hard slices and why our fixes failed), `d3_hypotheses.py` (storm, order value, cash and items tests). `m1_data.py` is a first look at the data.

## Credits and honest notes
- AI assistants were used throughout (allowed by the rules). The physics-model stages (`s1`, `s3`) and the first version of the timeline idea (`s_timeline.py`) came from a collaborator's AI-built scripts; we rebuilt them from raw data, checked them number for number, and rewrote parts in plainer style. The hybrids, the queue, river and key-average features, the stack, the blend and the analysis are ours.
- Neural nets and boosted trees use fixed seeds, but GPU kernels are not fully deterministic, so a rerun can differ by a few hundredths.
- Out-of-fold scores matched the public leaderboard within about 0.04 every time we checked.
