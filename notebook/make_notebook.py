"""Writes navapur_reproduce.ipynb (the Kaggle / Colab notebook) next to this file.

Usage:  python notebook/make_notebook.py  https://github.com/<user>/<repo>.git
The notebook clones the repo, finds the competition files, runs run_all.py and checks the result.
"""
import json
import os
import sys

repo_url = sys.argv[1] if len(sys.argv) > 1 else 'REPLACE_WITH_REPO_URL'


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(keepends=True)}


cells = [
    markdown("""
# Navapur Food Delivery Time: reproducing our submission from raw data

This notebook rebuilds our final `submission.csv` from `train.csv` and `test.csv` only (no cached results, no external data).
It runs every stage in `run_all.py`: physics model and boosted trees, our six-model stack (two small neural nets use the GPU),
the rider-timeline features, the main model (CatBoost with categorical columns, the slow stage) and the final blend.

**Story and findings:** `README.md` and `FINDINGS.md` in the repo. **Run time:** several hours on a Kaggle T4 (the GPU is used for the two small nets only; the main model runs on the CPU and is the slow part).

**What to expect.** On our own machine the main model scores 4.7289 out of fold and the final stage prints `nested-CV 4.7230` with weights about 0.066 (stack), 0.908 (main model), 0.026 (log-target CatBoost).
Two files are in our selection: the one made by this notebook on a Kaggle GPU (4.80171 public) and one from the same code on our own machine (4.79838 public). Other stage scores (out-of-fold RMSE): physics model 5.991, stack 5.648.
Kaggle run (about 3 hours): main model 4.7298 out of fold, nested-CV 4.7239, weights 0.067 / 0.907 / 0.026. The prediction file differs slightly from the one made on our machine (hardware and thread order change the number of trees), so run-to-run differences are expected.

Before running: attach the competition files as an input (a dataset that contains `train.csv`, `test.csv`, `sample_submission.csv`).
"""),
    code(f"""
import glob, os, shutil, subprocess, sys

REPO_URL = "{repo_url}"
WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else os.getcwd()
os.chdir(WORK)

# 1. Get the code: from an attached dataset if there is one, otherwise clone it from GitHub.
if not os.path.exists("repo"):
    attached = glob.glob("/kaggle/input/**/run_all.py", recursive=True)
    if attached:
        shutil.copytree(os.path.dirname(attached[0]), "repo")
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "repo"], check=True)
os.chdir("repo")
print("code folder:", sorted(os.listdir(".")))

# 2. Find the three competition files anywhere under /kaggle/input (or next to the notebook) and copy them to data/.
os.makedirs("data", exist_ok=True)
for name in ["train.csv", "test.csv", "sample_submission.csv"]:
    hits = glob.glob(f"/kaggle/input/**/{{name}}", recursive=True) + glob.glob(f"../**/{{name}}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{{name}} not found. Attach the competition data as an input.")
    shutil.copy(hits[0], f"data/{{name}}")
print(sorted(os.listdir("data")))
"""),
    code("""
# 3. Check the libraries and the GPU.
import importlib
for lib in ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "catboost", "torch"]:
    print(lib, importlib.import_module(lib).__version__)
import torch
print("GPU available:", torch.cuda.is_available())
"""),
    code("""
# 4. Run the whole pipeline (several hours). Output is printed stage by stage.
!python run_all.py
"""),
    code("""
# 5. Check the result.
import pandas as pd
sub = pd.read_csv("submission.csv")
print(sub.shape, sub.columns.tolist(), "| missing values:", int(sub.isna().sum().sum()))
print(sub.delivery_minutes.describe().round(2))
shutil.copy("submission.csv", "/kaggle/working/submission.csv") if os.path.exists("/kaggle/working") else None

# 6. Same ids as the sample file, no missing values, predictions in a sensible range.
sample = pd.read_csv("data/sample_submission.csv")
assert (sub.id.values == sample.id.values).all(), "ids differ from sample_submission.csv"
assert sub.delivery_minutes.notna().all() and sub.delivery_minutes.between(6, 200).all()
print("submission.csv is valid: ready to upload.")
"""),
]

notebook = {
    'cells': cells,
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python'}},
    'nbformat': 4, 'nbformat_minor': 5,
}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'navapur_reproduce.ipynb')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)
print('wrote', path)
