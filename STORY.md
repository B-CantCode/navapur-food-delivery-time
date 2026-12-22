# A Rider's Day in Navapur: how we reverse-engineered a delivery simulator

*Read this first. It tells the story of the data through one rider's day. Each chapter is one thing we discovered, how we knew, and what we built from it. The code for every chapter is in `src/`, and the full evidence is in `FINDINGS.md`.*

**The task:** predict `delivery_minutes` for 33,061 orders, given 77,382 past orders. Score = RMSE (lower is better).
**Where we ended:** out-of-fold RMSE 4.957, public leaderboard 4.915 (baseline was 6.65).

---

## 6:00 am: Meet the rider (the data)

A rider opens three different apps. Each app writes the time in its own way:

| App (partner) | How it writes the time | Orders |
|---|---|---|
| A | `28-01-2027 10:55` | 31,648 |
| B | `2027-01-28 10:55:20` | 37,200 |
| C | `2027-01-28T05:25:20Z` (UTC, five and a half hours behind) | 8,534 |

**What we saw:** partner C's orders took about 11 to 12 minutes longer than the others.
**How we knew:** after converting C's UTC times to local time (+5:30), its "slow" hours lined up with everyone else's rush hours. The gap was a clock mistake, not slow riders.
**What we built:** `add_time_columns` in `src/s3_v49_physics.py`, a partner detector based on the shape of the text.

Also messy: 12 spellings of vehicles (`Bike`, `MOTORCYCLE`, `scooty`...) became 4 real vehicles, and 11 spellings of payment became 4. Try it yourself: `learn/m1_data.py`.

---

## 8:00 am: The rider picks up the order (restaurants and riders)

**What we saw:** restaurant GPS points were never exactly the same, only close.
**How we knew:** points within about 50 m of each other, with the same cuisine, formed tight blobs. That gave about 545 restaurants. Each one has its own base preparation time.
**The riders:** there are no rider ids in the data, so we made a fingerprint from partner + vehicle + age + rating. That gave about 300 riders. Some fingerprints are shared by several riders (17 groups), which is one of the things we could not untangle.
**What we built:** `group_close_points`, `add_restaurant_ids`, `add_rider_ids`.

---

## 9:30 am: The kitchen is busy (the queue)

**What we saw:** the same restaurant was slower when many orders arrived close together.
**How we knew:** counting orders at the same restaurant in the last 15 and 30 minutes predicted extra waiting. A queue that fades with time (every earlier order counts 1, but less and less) worked best.
**What we built:** `add_kitchen_queue`.

Your five driver ideas were tested here too (full table in `FINDINGS.md`, section 3):
- *Waiting for a big order:* more items cost time, roughly 39 min with 1 item up to 43 min with 5 to 8 items.
- *Cash change delay:* a small effect, about 0.35 min. Not a big story.
- *Order value:* no effect on how much a storm slows things down.

---

## 11:00 am: The river (geometry)

**What we saw:** some trips were much longer than the straight line between restaurant and drop.
**How we knew:** plotting the errors on a map showed a line that no trip crossed freely. There is a **hidden river with four bridges**. About 14.4% of trips cross it, and the route is restaurant, then bridge, then drop.
**What we built:** `add_river_columns`: which side of the river each end is on, which bridge is best, and the real road distance.
**Why it matters:** this single discovery was the biggest jump in the score.

---

## 1:00 pm: It starts to rain (storms and rush hour)

**What we saw:** on 19 days out of 120 everybody was slower, in every area and for every vehicle.
**How we knew:** adding a per-day factor to the model found the same 19 days that a simple "slow day" flag found. Storm days cost about 1.85 extra minutes per km. All vehicles slowed down by roughly the same ratio (1.26 to 1.34), so no vehicle is "storm-proof".
**What we built:** the `day_factor` and `hour_factor` inside the physics model (`fit_physics_model`).

---

## 6:30 pm: The same address, again (drop hubs)

**What we saw:** some drop-off places always cost extra, whoever the rider was.
**How we knew:** about 3,693 hubs (drops within 40 m of each other); about 10% of them added 8 to 11.5 minutes.
**What we built:** `add_drop_hub_ids`.

---

## 9:00 pm: The rider gets tired (the 9-week cycle)

**What we saw:** a rider's rating moves in a repeating 63-day cycle (9 weeks), and speed moves with it.
**How we knew:** adding the position in the cycle (and its sine and cosine) improved all 5 folds of cross-validation.
**What we built:** `week_mod_9`, `sin_w9`, `cos_w9`, and a rider-per-cycle-phase pace in the physics model.

---

## Night: what is left (honest limits)

- On ordinary orders (56% of rows) we are already at RMSE 3.69. The other 44% (storm days, river crossings, confused rider groups) carry most of the error, and every fix we tried there got worse out of fold. We cannot say how much of that is noise.
- Two places still lose the most: trips crossing the river (14.6% of rows, 31% of the error) and the shared-fingerprint rider groups (11% of rows, 37% of the error). We tried models for both and they got worse out of fold, so we kept them out.
- Things we tried that did not help (and why we stopped): row id, payment type, neighbour kernels, latent factors, heavy-tail losses, dropping outliers, neural nets alone, depth-10 trees.

---

## How the pieces become one prediction

```
physics model (ALS)  ->  CatBoost learns its mistakes  ->  blend of 6 models  ->  submission
   "the story above"      (hybrid, stages 4 and 5)           (stage 7)
```

Run everything with `python run_all.py` (about 2 to 2.5 hours on a laptop). Each stage prints a score you can check against the table in `README.md`.
