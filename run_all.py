"""Run the whole pipeline, from the raw data to submission.csv.

Usage (from the repo root):
    python run_all.py                 # all stages
    python run_all.py --start 6       # restart from stage 6 (earlier results are kept in work/)

Folder layout it expects:
    data/train.csv, data/test.csv, data/sample_submission.csv      (the competition files)
    artifacts/*.npz                                                  (the river files shipped with the repo)
    work/                                                            (created here: all the stage outputs)
"""
import argparse
import os
import subprocess
import sys
import time

PYTHON = sys.executable

# (number, description, command)
STAGES = [
    (1, 'v16 physics model + CatBoost (river v3)',
     [PYTHON, 'src/s1_v16_gemini.py']),
    (2, 'hybrid on the v16 base, with the 9-week cycle',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v16_features.npz', '--depth', '6', '--seed', '1000',
      '--out', 'work/hybrid_w9.npz']),
    (3, 'physics model v5 (river v4) + boosted trees',
     [PYTHON, 'src/s3_v49_physics.py']),
    (4, 'hybrid on the v49 base, depth 6',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--depth', '6', '--seed', '1100',
      '--out', 'work/hybrid2.npz']),
    (5, 'hybrid on the v49 base, depth 8',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--depth', '8', '--seed', '3100',
      '--out', 'work/hybrid_cb8.npz']),
    (6, 'our six-model stack (trees and two neural nets)',
     [PYTHON, 'src/s6_stack_v6.py']),
    (7, 'rider timeline features',
     [PYTHON, 'src/s_timeline.py']),
    (8, 'hybrid with timeline features, depth 6',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--extra', 'work/v81_timeline_features.npz',
      '--depth', '6', '--seed', '1100', '--out', 'work/hybrid_tl.npz']),
    (9, 'hybrid with timeline features, depth 8',
     [PYTHON, 'src/s_hybrid.py', '--base', 'work/v49_features.npz', '--extra', 'work/v81_timeline_features.npz',
      '--depth', '8', '--seed', '3100', '--out', 'work/hybrid_tl8.npz']),
    (10, 'blend everything into submission.csv',
     [PYTHON, 'src/s7_blend.py']),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1, help='first stage to run')
    args = parser.parse_args()

    os.makedirs('work', exist_ok=True)
    for number, description, command in STAGES:
        if number < args.start:
            continue

        print('=== stage %d: %s' % (number, description), flush=True)
        started = time.time()
        exit_code = subprocess.run(command).returncode
        print('=== stage %d done in %.0fs (exit code %d)' % (number, time.time() - started, exit_code), flush=True)

        if exit_code != 0:
            sys.exit(exit_code)


if __name__ == '__main__':
    main()
