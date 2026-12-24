# The story: one rider's day in Navapur

The long version of our discoveries, told as one rider's day. Short version: the slide deck. Every number and every dropped idea: [FINDINGS.md](FINDINGS.md).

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
On 19 of 120 days everybody is slower, in every area and for every vehicle by a similar ratio (1.25 to 1.39). A per-day factor in the model finds them (`analysis/d4_storm_days.py`).

### 6:30 pm. The same address, again
Some drop-off places cost extra whoever the rider is: about 3,693 drop hubs (drops within 40 m), and about 10% to 20% of the hubs we can measure add roughly 5 to 10 minutes (after shrinking toward zero).

### 9:00 pm. The nine-week rating cycle
A rider's rating repeats on a 63-day cycle. Adding the position in the cycle improved every cross-validation fold.

### Late evening. A rider can only do one order at a time
Line up one rider's orders in time. The gap to the previous and next order, and how far the rider had to ride from the last drop to this restaurant, say how long a delivery can have taken. These "timeline" features use only the inputs of train and test orders (never the target) and gave a further gain.

### Night. What is left
On ordinary orders (56% of rows: no river crossing, no shared rider fingerprint, no storm day) the error of our older model was 3.69 and that of the categorical model is 3.49. The rest sits in hard slices: river crossings (7.29 down to 6.74) and rider fingerprints shared by several riders (9.16 down to 8.85). Separate add-on models tried on those slices got worse out of fold (`analysis/d2_error_budget.py`, run on the older model), but the categorical main model improved every slice, so part of the "hard" error was recoverable. A floor measured from one model's residuals moves when the model improves (the clean-slice error went below the 3.87 "bell-curve floor" we had computed from the older model), so we do not claim to know the true noise floor.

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
