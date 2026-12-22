# Navapur delivery-time prediction (AI Confluence 2026) - team Tung

Goal: reproduce the submitted file `submission_blend7`-equivalent from the raw `train.csv` / `test.csv` only.
Work in progress: stage list below is the build plan; stages marked [done] have been run and checked.

## Stages (each reads only the raw data and earlier stage outputs)
| Stage | Script | Output | Check value (OOF RMSE) | Time (8 threads) |
|---|---|---|---|---|
| 1 | `src/s1_v16_gemini.py` (ALS physics model + CatBoost, shipped river v3) | `work/v16_features.npz` | 5.2136 [done] | ~6 min |
| 2 | `src/s_hybrid.py --base work/v16_features.npz --depth 6` (adds our encodings + 9-week cycle) | `work/hybrid_w9.npz` | 5.0293 [done] | ~14 min |
| 3 | `src/s3_v49_physics.py` (ALS v5, river v4, 9-week features) | `work/v49_models.npz`, `work/v49_features.npz` | CB6-log 5.2433 [done] | ~11 min |
| 4 | `src/s_hybrid.py --base work/v49_features.npz --depth 6` | `work/hybrid2.npz` | 5.0239 [done] | ~14 min |
| 5 | `src/s_hybrid.py --base work/v49_features.npz --depth 8` | `work/hybrid_cb8.npz` | 4.9956 [done] | ~33 min |
| 6 | our six-model stack (`final4.py`, to be cleaned) | `work/v6.npz` | 5.649 | to measure |
| 7 | convex blend (weights fitted on OOF, nested-CV checked) | `submission.csv` | 4.9567 (CV) | seconds |

Blend7 public score: 4.91457. Cross-validation has matched or beaten the public score each time (within 0.04).
