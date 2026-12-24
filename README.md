# Navapur Food Delivery Time: reading a fictional city

## 👉 [**Don't read all this. Open the interactive deck.**](https://b-cantcode.github.io/navapur-food-delivery-time/)

Click through the city: close a bridge, zoom into a restaurant, replay every discovery. Arrow keys move between slides.

AI Confluence 2026 (IIT Guwahati), Team **Tung**. Predict `delivery_minutes` for 33,061 orders from 77,382 past orders (score: RMSE, lower is better).

![The city we found: dots become restaurants, a river with three bridges, a rider's day, a late clock, a 63-day swing and storm days](assets/city.gif)

| | RMSE |
|---|---|
| Predict the average for every order | 18.5 |
| Physics model (ALS) alone, out of fold | 5.991 |
| Main model: CatBoost on the physics model's mistakes, out of fold | 4.729 |
| Final blend, out of fold (nested CV) | 4.723 |
| Final blend, public leaderboard | 4.798 |

Raw `train.csv` and `test.csv` only: no external data, no hand-labelling, no cached model results. The one fitted input shipped with the repo is the river line (`artifacts/river_*.npz`), found from the training data.

## Reproduce

Open `notebook/navapur_reproduce.ipynb` on Kaggle (attach the competition files, Run all, about 3 to 4 hours). It clones this repo, runs `python run_all.py` (5 stages) and checks `submission.csv`.
Or locally: put the three competition files in `data/` and run `python run_all.py` (needs numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, torch; a GPU is used only by two small nets).

**Expect small differences.** If it prints physics about 5.99 and main model about 4.73, it reproduced.

| | Our machine | Kaggle run |
|---|---|---|
| Physics, out of fold | 5.991 | 5.99053 |
| Main model, out of fold | 4.7289 | 4.7298 |
| Blend, nested CV | 4.7230 | 4.7239 |
| Weights (stack / main / log-target) | 0.066 / 0.908 / 0.026 | 0.067 / 0.907 / 0.026 |
| Public score of that run's file | 4.79838 | 4.80171 |

- Same machine type and code: identical (two Kaggle GPU runs gave byte-identical files).
- Different machine: CatBoost stops at different tree counts, so files differ (RMSE 0.27 between them; scores move about 0.001 out of fold, 0.003 public).
- Local out-of-fold scores are about 0.075 optimistic against the public leaderboard.

## Where things are

- **Main discoveries and explanations:** the slide deck and the project description on the submission page. Longer story: [STORY.md](STORY.md). Every number and dropped idea: [FINDINGS.md](FINDINGS.md).
- **Code:** `run_all.py` (5 stages) calls `src/`; `analysis/` has the scripts behind the claims; `notebook/` builds the Kaggle notebook.

## Honest notes

- AI assistants were used (allowed by the rules). The first physics-model scripts and the first timeline idea came from a collaborator's AI-built scripts; we rebuilt them from raw data and checked them number for number.
- We do not claim a noise floor: a better model beat the floor we had measured.
