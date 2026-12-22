# Discovery modules (D1 to D6)

Each module has the same shape, so you can learn it in 15 minutes:
**Say it in 30 seconds** → **How we found it** → **The evidence** → **Likely judge questions** → **Be honest about**.

**How novel is each one?** This is my belief, not a fact. I cannot see what other teams found.

| Module | Finding | Found | My view of novelty |
|---|---|---|---|
| D1 | Where the noise is small and where the error lives | today | Medium-high: the error budget is the new part |
| D2 | The hard slices in detail, and why our fixes failed | today | High: few teams will have measured it |
| D3 | Driver-experience ideas tested one by one (most are NOT in the data) | today | Medium-high: negative results with numbers |
| D4 | The 9-week rating cycle | earlier | High: hard to stumble on |
| D5 | The hidden river with four bridges | earlier | Medium-high: others may have found a river, the route model is ours |
| D6 | Three apps, one clock mistake, drop hubs | earlier | Low-medium: likely shared, so keep it short |

---

## D1. Where the noise is small and where the error lives

**Say it in 30 seconds**
"On ordinary orders, which are 56% of the data, our model is already at RMSE 3.69. The overall score of 5.0 is dragged up by three hard slices: river crossings, rider groups we cannot tell apart, and storm days. On clean orders the noise is about 1.8 minutes plus 7.8% of the trip time. We tried to fix the hard slices and every fix made things worse, so we do not know how much of that error is noise."

**How we found it** (`learn/d1_noise.py`)
1. Build a clean slice: no river crossing, no confused rider group, no storm day (43,465 orders).
2. Look at the mistake as a share of the prediction. Its core is a bell curve with robust sd 9.6%.
3. Fit the noise law: variance = 3.14 + (0.078 x prediction)^2.
4. Check the tail: 1.1% of orders lie beyond +3 robust sd, against 0.13% for a bell curve. The upper tail is heavy.
5. Split ALL orders into four slices and compare each slice's share of rows with its share of squared error.

**The evidence**
| Slice | Rows | RMSE | Share of squared error |
|---|---|---|---|
| Clean | 56.2% | 3.69 | 30.7% |
| Storm day only | 20.0% | 4.38 | 15.4% |
| Confused rider group | 9.2% | 7.85 | 22.8% |
| Crossing the river | 14.6% | 7.29 | 31.1% |

**Gaussian check on clean orders** (mistake as a share of the prediction, `learn/d1_noise.py`):

| Quantile | Observed | Bell curve with the same median and robust sd |
|---|---|---|
| 0.5% | -0.250 | -0.254 |
| 2.5% | -0.187 | -0.195 |
| 10% | -0.124 | -0.129 |
| 25% | -0.068 | -0.071 |
| 50% | -0.006 | -0.006 |
| 75% | 0.062 | 0.059 |
| 90% | 0.129 | 0.118 |
| 97.5% | 0.220 | 0.183 |
| 99.5% | 0.342 | 0.243 |

The lower half and the middle match a bell curve closely. Only the upper tail runs away (rare big delays).

**Why the size of the noise is only an upper bound:** these mistakes also contain our model's own error, so the measured noise shrinks as the model improves. With an older, weaker model (OOF RMSE 5.71) the relative spread was about 11.3%; with the final model (4.99) it is 9.6%. The shape is certain; the exact size and the floor are not.

**Likely questions**
- *"What is your noise floor?"* We don't know it. Clean orders are at 3.69, which is an upper bound on the pure noise there. The hard slices might hold noise or information we cannot see.
- *"Are you at the limit?"* We have no proof either way. Fixes for the hard slices all failed out of fold (see D2).
- *"Why is the upper tail heavy?"* Unknown. Heavy-tailed losses (Student-t, Huber, log) did not help.

**Be honest about**
- An earlier version of this module claimed a floor of 4.8 to 5.2. It came from residuals of an older, weaker model on a narrow slice (motorcycles only), so it overstated the noise. We checked it with the final model and withdrew the claim.
- The "clean slice" depends on how we define it. The storm flag here is crude (24 slow days; the physics model finds 19).

---

## D2. Where the remaining error lives (the error budget)

**Say it in 30 seconds**
"We asked: where do the mistakes come from? Two places hold most of the error. River-crossing trips are 14.6% of rows but 31% of the squared error. Rider-fingerprint groups that hide several riders are 11% of rows but 37% of it. We then tried to fix both and failed in a useful way: every fix made the out-of-fold score worse."

**How we found it:** split the out-of-fold residuals by group and compare each group's share of rows with its share of the squared error (SSE).

**The evidence**
| Group | Share of rows | Share of SSE | RMSE |
|---|---|---|---|
| Trips crossing the river | 14.6% | 31% | 7.29 |
| Confused rider groups (17 groups) | 11.0% (8,544 rows) | 37% | 9.16 |

- Crossing trips: the residual average is about 0 for every bridge and direction (−0.1 to 0.2) and flat by hour. The error grows with the detour (RMSE 5.6 to 10.1). So we are not biased; those trips are just harder to predict.
- Residual model on geometry and time for crossings: 7.29 → 7.42 (worse).
- Collided groups: about 15% of rows are more than 8 minutes too low and about 15% more than 8 too high. A residual model on rider id: 9.16 → 9.29, with all features 9.38 (worse).

**Likely questions**
- *"Why not just fix the collided groups?"* We cannot tell the riders apart with the information given, and the fixes overfit.
- *"How do you know the bias is zero?"* Group averages of the residual, by bridge and direction.

**Be honest about:** this explains where the error is, not why. We don't have the simulator's source.

---

## D3. Testing a driver's real-life ideas (mostly negative results)

**Say it in 30 seconds**
"We turned five things a delivery driver would say into tests: kitchen delay, waiting for a big order, bad roads and vehicle type, rain and order value, and cash change. Most of them are not in the data, and we can show it."

**The evidence**
| Idea | Test | Result |
|---|---|---|
| Storms hurt some vehicles more | ratio of storm to normal speed per vehicle | 1.26 to 1.34 for all four vehicles; none is spared |
| Storms hurt expensive orders more | same ratio by order-value group | 1.34 / 1.31 / 1.31, flat |
| Cash orders are slower (change delay) | regression after the physics model | −0.35 ± 0.13 min; cash × value 0.0002 ± 0.0003 |
| Big orders wait longer | mean minutes by item count | 39.0 (1 item) to 43.0 (5 to 8 items), roughly linear; only 4 orders have more than 8 items |
| Storm days | per-day factor in the model | 19 slow days out of 120 (+1.85 min/km); my crude flag found 24 |

**Likely questions**
- *"Why report failed ideas?"* They show the effect sizes. Without the test, a feature would be a guess.
- *"Why 19 days and not 24?"* The model's day factor is the better estimate; the crude flag also catches ordinary busy days.

**Be honest about:** "no effect found" means "none detectable at this sample size", not "none exists".

---

## D4. The 9-week rating cycle

**Say it in 30 seconds**
"A rider's rating repeats every 63 days, 9 weeks. Position inside the cycle (and its sine and cosine) improved every one of the 5 cross-validation folds. We also added a pace term for each rider at each phase of the cycle in the physics model."

**How we found it:** plotting residuals against `week_idx` showed a repeating pattern; the best period was 9 weeks; we tested the new features on all folds.

**Likely questions**
- *"Isn't that overfitting?"* It helped all 5 folds, and it is a smooth, low-dimensional feature (3 columns).
- *"Why 9?"* It was the period with the clearest effect; we have no external reason.

**Be honest about:** we found the cycle in the data but have no way to confirm the generator's own period.

---

## D5. The hidden river with four bridges

**Say it in 30 seconds**
"Some trips were much longer than the straight line. A map of the errors showed a line that nobody crosses freely: a river with four bridges. About 14.4% of trips cross it, and the route is restaurant → bridge → drop. Adding the road distance was our biggest single jump."

**The evidence:** bridge latitudes about 16.4404, 16.5273, 16.579, 16.6003. Verified on held-out data.

**Likely questions**
- *"How did you find the bridges?"* By fitting the river line and finding which gaps trips actually use.
- *"Why is it so costly to cross?"* The detour: error grows with detour length.

**Be honest about:** the later river file (v4, 82 knots) came from our collaborator's tool; we can explain it but we did not derive every knot.

---

## D6. Three apps, one clock mistake, drop hubs (keep short)

- Three time formats: A `dd-mm-yyyy HH:MM` (5-minute rounding, about 25% rider age missing), B ISO with seconds, C UTC with a Z. C's extra 11 to 12 minutes disappeared after adding 5:30.
- Drop hubs: about 3,693 clusters of drops within 40 m; about 10% add 8 to 11.5 minutes.

**Likely question:** *"Is partner C really slower?"* After the clock fix, only a small bias remains (−0.87 min).

---

## What to do with these modules
1. Read D1 and D2 first: they are the ones most likely to be new to the judges. Run `python learn/d1_noise.py`, `d2_error_budget.py` and `d3_hypotheses.py` from the repo root (after stages 3 and 5 of `run_all.py`).
2. For each, say the 30-second version out loud three times.
3. Run `learn/m1_data.py` first if you haven't.
