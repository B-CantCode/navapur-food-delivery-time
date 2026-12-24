# Navapur food delivery time: what we found in the data and how we proved it

Team Tung (AIC20260031). Task: predict `delivery_minutes` for 33,061 test orders from 77,382 training orders. Metric: RMSE.

All numbers below come from 5-fold out-of-fold (OOF) predictions on the training set unless stated. "Held-out" means the effect was measured on rows the fitting step never saw.

## 0. The short version

The data behaves like a **simulator**, not like a scrape of real deliveries. We reverse-engineered the pieces it is built from:

1. Three delivery **partners** with different pace and bias (visible in the timestamp format).
2. About 545 **restaurants** and about 300 **riders** that can be recovered from noisy GPS and rider attributes.
3. A hidden **river with three bridges** that forces a detour for 14% of trips.
4. A **kitchen queue** at each restaurant.
5. **Storm days** (about 19 of 120) that slow the whole city.
6. A **9-week cycle** in rider rating.
7. Tight **destination hubs** where some drops cost extra minutes.
8. **Noise** that is multiplicative (about 11% of trip time) plus a small additive part and rare big delays.

Public leaderboard: 4.915 (blend7). Out-of-fold: 4.957 (nested). Where the error sits: on clean orders (56% of rows) our RMSE is 3.69; the rest comes from three hard slices (see 2.9). We do not claim to know the true noise floor.

## 1. How we think the data was made (the generator, reverse-engineered)

Read this as a recipe. Each line is something we could measure.

```
city        = a small fictional city "Navapur" (about 16.52 N, 75.04 E)
river       = a polyline across the city, crossable only at 3 bridges
restaurants = ~545 fixed points (GPS jittered per order), each with a cuisine and its own base prep time
riders      = ~300 people: partner, vehicle, age, rating -> each has a speed
partners    = A, B, C   (different timestamp formats; C is in UTC; C is about +11 min slower)
for each order:
    pick restaurant, pick drop point (often inside a tight destination hub), pick rider
    travel = road_distance(restaurant -> bridge -> drop if it crosses the river else straight line)
             x rider pace x hour-of-day multiplier x day multiplier (storm days are slower)
    kitchen = restaurant base time + queue effect (orders in the last 15-30 min)
    extras  = items, cash on delivery (small), drop hub (about +5 to +10 min after shrinking, for 10 to 20% of measurable hubs)
    delivery_minutes = (travel + kitchen + extras) x multiplicative noise + small additive noise + rare random delays
```

## 2. The discoveries, one by one

Each block: what, how we came across it, how we proved it, what it was worth.

### 2.1 Three partners hidden in the timestamp format
- **Came across it:** the `order_time` column has three formats: `dd-mm-yyyy HH:MM`, `YYYY-MM-DD HH:MM:SS`, `YYYY-MM-DDTHH:MM:SSZ`.
- **Hunch to proof:** the three formats are three data sources. Rows in A are rounded to 5 minutes, have ratings in halves, and about 25% are missing `rider_age`. Partner C ends in `Z` (UTC), so its local clock is 5:30 ahead, and its trips run about 11 minutes slower with a bias of about -0.87 min left after that.
- **Used as:** partner id (a feature), time-zone correction for C, separate rider fingerprints.
- Figure: `eda/04_categorical_vs_output.png`.

### 2.2 Restaurants recovered from jittered GPS
- **Came across it:** restaurant coordinates differ slightly between rows of the same place.
- **Proof:** clustering the points (50 m, same cuisine) gives about 545 restaurants. A per-restaurant offset explains a real part of the variance on held-out rows.
- Figure: `eda/08_clusters.png`.

### 2.3 Riders recovered from a fingerprint
- **Came across it:** `rider_age`, `rider_rating`, vehicle and partner repeat in fixed combinations.
- **Proof:** the fingerprint (partner, vehicle, age, rating) gives about 300 riders. Their pace differs stably across the 120 days. Caveat: 83 coarser (partner, vehicle, age) groups hide two or more people, which is the main remaining error (section 4).

### 2.4 A hidden river with three bridges
- **Came across it:** the straight-line distance predicts time well on one side of the city and badly across it. Plotting the residual by position showed a line.
- **Proof:** we fitted a polyline river plus bridge crossings; 14.4% of trips cross, and for those the route is restaurant, bridge, drop. With the same physics model, held-out RMSE falls from 8.55 (straight line) to 5.99 (river route); with the finer river line, removing any of the 3 bridges raises it to 8.8 to 9.7, and adding a 4th at 16.579 makes it worse (6.01 to 6.49). Using the second-best bridge fits worse than the best one. An earlier, coarser river file had 4 bridges; the extra one only helped because that line was less accurate. All four vehicle types use the bridges, and alleys or bypasses do not exist (every vehicle pays the full detour; straight-line p=2 fits best).
- **Worth:** the single biggest structural feature. Crossing trips are 14.6% of rows but 31% of the remaining squared error, and that error is now unexplained by geometry (see 4.1).
- Figures: `eda/06_maps.png`, `eda/09_city_map.png`.

### 2.5 The kitchen queue
- **Came across it:** this started from the idea of a rider waiting while a kitchen is busy.
- **Proof:** the number of orders at the same restaurant in the previous 15 to 30 minutes predicts extra minutes on held-out rows.
- **Worth:** a clear gain. (Detailed per-restaurant time-of-day prep profiles added nothing beyond the offset.)

### 2.6 Storm days
- **Came across it:** the average minutes per kilometre jumps on a set of whole days.
- **Proof:** about 19 of 120 days are slow, about +1.85 min/km, city-wide. Re-checked on raw data: on the model's 19 days every vehicle type slows by 25% to 39%, and cheap and expensive orders slow alike (ratio 1.37, 1.34, 1.34; `analysis/d4_storm_days.py`), so there is no vehicle or order-value interaction.

### 2.7 The 9-week rider-rating cycle
- **Came across it:** Gemini noticed that the set of ratings in a rider group repeats with a period of 9 weeks; we checked it independently.
- **Proof:** per-group periodograms of residuals peak around 60 to 70 days; the 63-day phase features cut the error on all five folds (hybrid 5.0732 to 5.0293).
- **Caveat:** 120 days is only about 1.9 cycles, so the exact period is hard to pin down.

### 2.8 Destination hubs
- About 3,693 hubs at 40 m. About 10 to 20% of measurable hubs add roughly +5 to +10 minutes (shrunk toward zero; the unshrunk size is larger). Found by clustering drop points and checking the residual.

### 2.9 Where the error lives (run `analysis/d1_noise.py` and `analysis/d2_error_budget.py`)
Out-of-fold RMSE of our best single model is 4.9956. Splitting all orders into four slices that do not overlap:

| Slice | Rows | RMSE | Share of squared error |
|---|---|---|---|
| Clean (no river crossing, no confused rider group, no storm day) | 56.2% | 3.69 | 30.7% |
| Storm day only | 20.0% | 4.38 | 15.4% |
| Confused rider group (17 groups) | 9.2% | 7.85 | 22.8% |
| Crossing the river | 14.6% | 7.29 | 31.1% |

- On the clean slice the mistake (as a share of predicted time) has a robust sd of 9.6%. The noise law fit is variance = 3.14 + (0.078 x prediction)^2, so about 1.8 min fixed plus 7.8% relative. The upper tail is heavier than a bell curve (1.1% beyond +3 sd against 0.13%).
**Gaussian check on clean orders** (mistake as a share of the prediction, `analysis/d1_noise.py`):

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

- The clean-slice error is an upper bound on pure noise, because it also contains our model's own mistakes. So clean orders are close to as good as they can get.
- The rest sits in the hard slices. Extra models for crossing trips and confused riders made the out-of-fold score worse (7.29 to 7.42, 9.16 to 9.29 / 9.38), so we left them out. We cannot tell whether that error is noise or hidden information.
- CORRECTION: an earlier version of this document claimed a floor of 4.8 to 5.2. It came from a narrower slice and residuals of an older, weaker model, so it overstated the noise. We withdraw that claim. The true floor is unknown; it lies somewhere between the clean-slice level and the current score.

## 3. What we thought first (the rider's day), and what the data said

We started from what a delivery rider goes through and tested each idea.

| Idea | Result |
|---|---|
| Restaurant calls the rider, food lag outside heavy-traffic zones | Restaurant base time: found. Traffic-zone, neighbour and time-place kernel features: no gain. The rider-to-restaurant leg is not observable. |
| Waiting while food is made and crowded kitchens | Found: kitchen queue (2.5). More items add time (mean 39.0 min at 1 item, 43.0 at 5 to 8, about 4 minutes more, roughly linear); only 4 rows have more than 8, so no spill penalty is detectable. |
| Bad roads, bumps, cars slower than bikes | Vehicle pace differs and is used. Alleys or bypass: all vehicles pay the full detour. Road-quality zones: no gain. |
| Floods and expensive orders | Storm days found (2.6); no vehicle or order-value effect beyond the common slowdown. |
| Cash payment and counting change | Cash on delivery adds about +0.2 min; no extra delay growing with the bill (coefficient 0.0002 +- 0.0003). Not present in this data. |

## 4. What is left, and why we think it is noise

### 4.1 Crossing trips
Residual mean is about 0 for every bridge and direction (-0.1 to 0.2 min), flat across hours. RMSE grows with detour (5.6 to 10.1), the same multiplicative noise. A model asked to predict the residual from geometry and time did worse out of fold.

### 4.2 Collided rider groups
17 groups hold 11% of rows and 37% of the squared error. About 15% of their rows are more than 8 minutes too slow and 15% more than 8 minutes too fast: two or more riders share a fingerprint. Neither rider id, week, hour nor all features predicts which rider took an order (every attempt did worse out of fold). A busy-rider exclusion idea gives only about 0.001 RMSE.

## 5. Things we tested and dropped (so you can see the checks were real)

Row id and order, payment type (cash about +0.2 min), neighbour and space-time kernels, latent factorisation, zone and geometry features, log / Huber / Student-t loss (5.722 vs 5.714), dropping outliers, rider x restaurant pair feature (5.728 vs 5.714), restaurant carry-over (corr 0.02 to 0.04), rider rating changes (about 0.01), timestamp seconds (0.00), vehicle-specific bridges, kitchen time-of-day profiles (corr 0.1), rider batching (same-fingerprint overlap rates equal to a shuffled control), neural nets alone (6.5 to 7.6), smarter blending (at most 0.01).

## 6. The model, in one paragraph

A physics-style model (additive restaurant, drop-hub, kitchen, items, cash and partner terms, plus road distance x rider pace x hour x day) is fitted by alternating least squares. Gradient-boosted trees (CatBoost, LightGBM) then learn the residual from the model's own out-of-fold outputs plus our encodings (queue, river geometry, hubs, pace-per-km by key, 9-week phase). The final prediction is a convex blend of five models whose weights are fitted on out-of-fold predictions and checked with nested cross-validation.

| Model | OOF RMSE |
|---|---|
| Physics model alone | about 6.0 |
| Gemini-style CatBoost on the physics features | 5.2136 |
| Our encodings + 9-week hybrid | 5.0293 |
| Our encodings on the v49 base | 5.0239 |
| Same, depth 8 | 4.9956 |
| Final blend (nested CV) | 4.9567 |
| Public leaderboard | 4.9146 |

## 7. Honest limits

- We do not know the true noise floor. The clean-slice RMSE (3.69) is an upper bound on pure noise there; the hard slices may hold either noise or information we cannot see.
- Two of the boosted models pick their tree count on the validation fold (small optimism).
- The physics model's out-of-fold features have a mild coupling across folds.
- Neural nets in one blend member are not bit-for-bit repeatable.
- Cross-validation has matched or slightly beaten the public score so far (4.957 predicted, 4.915 observed).
