"""Run the whole pipeline, from the raw data to submission.csv.

Usage (from the repo root):
    python run_all.py                    # the 5 stages of the final pipeline
    python run_all.py --start 4          # restart from stage 4 (earlier results are kept in work/)
    python run_all.py --with-older       # also run the older models (weight 0 in the final blend; kept for the story)

Folder layout it expects:
    data/train.csv, data/test.csv, data/sample_submission.csv      (the competition files)
    artifacts/*.npz                                                  (the river files shipped with the repo)
    work/                                                            (created here: all the stage outputs)

How the final submission is made
--------------------------------
    stage 1  physics model (ALS) + boosted trees         -> work/v49_features.npz, work/v49_models.npz
    stage 2  our six-model stack (trees + two nets)      -> work/v6.npz
    stage 3  rider timeline features (83 columns)        -> work/v81_timeline_features.npz
    stage 4  hybrid with CatBoost categorical columns    -> work/hybrid_cat.npz   (the main model, slow: ~3.5 h on 8 CPU threads)
    stage 5  blend -> submission.csv
"""
import argparse
import os
import subprocess
import sys
import time

PYTHON = sys.executable

# (number, description, command)
STAGES = [
    (1, 'physics model v5 (river v4) + boosted trees',
     [PYTHON, 'src/s3_v49_physics.py']),
    (2, 'our six-model stack (trees and two neural nets)',
     [PYTHON, 'src/s6_stack_v6.py']),
    (3, 'rider timeline features',
     [PYTHON, 'src/s_timeline.py']),
    (4, 'hybrid with CatBoost categorical columns (the main model)',
     [PYTHON, 'src/s_hybrid_cat.py', '--base', 'work/v49_features.npz', '--extra', 'work/v81_timeline_features.npz',
      '--depth', '6', '--seed', '1100', '--out', 'work/hybrid_cat.npz']),
]

# The older models. They were the best we had before the categorical hybrid; in the final blend their weight is 0.
OLDER_STAGES = [
    (11, 'v16 physics model + CatBoost (river v3)',
     [PYTHON, 'src/s1_v16_gemini.py']),
    (12, 'hybrid on the v16 base, with the 9-week cycle',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v16_features.npz', '--depth', '6', '--seed', '1000',
      '--out', 'work/hybrid_w9.npz']),
    (13, 'hybrid on the v49 base, depth 6',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--depth', '6', '--seed', '1100',
      '--out', 'work/hybrid2.npz']),
    (14, 'hybrid on the v49 base, depth 8',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--depth', '8', '--seed', '3100',
      '--out', 'work/hybrid_cb8.npz']),
    (15, 'hybrid with timeline features, depth 6',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--extra', 'work/v81_timeline_features.npz',
      '--depth', '6', '--seed', '1100', '--out', 'work/hybrid_tl.npz']),
    (16, 'hybrid with timeline features, depth 8',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--extra', 'work/v81_timeline_features.npz',
      '--depth', '8', '--seed', '3100', '--out', 'work/hybrid_tl8.npz']),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1, help='first stage to run')
    parser.add_argument('--with-older', action='store_true', help='also run the older models and blend them in')
    args = parser.parse_args()

    stages = list(STAGES)
    blend = [PYTHON, 'src/s7_blend.py']
    if args.with_older:
        stages += OLDER_STAGES
        blend.append('--include-older')
    stages.append((5, 'blend everything into submission.csv', blend))

    os.makedirs('work', exist_ok=True)
    for number, description, command in stages:
        older = number > 5
        if (not older and number < args.start) or (older and args.start > 4):
            continue

        print('=== stage %d: %s' % (number, description), flush=True)
        started = time.time()
        exit_code = subprocess.run(command).returncode
        print('=== stage %d done in %.0fs (exit code %d)' % (number, time.time() - started, exit_code), flush=True)

        if exit_code != 0:
            sys.exit(exit_code)


if __name__ == '__main__':
    main()
