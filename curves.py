"""Learning and validation curves, written to reports/curves.json for the dashboard.
Run by train.py, or alone: python curves.py [learning|validation]  (about 15 min on 1 CPU).
Runs at import time (no main guard), so call it as a script.
"""
import json
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import validation_curve

from core import FEATURES, MODEL, build_dataset, gap_runs, make_pipeline, run_block_splits
from models import SEED, gb, lr, rf, stack

warnings.filterwarnings("ignore")
OUT = MODEL.parent.parent / "reports" / "curves.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
N_ROWS, SCORING = 15000, "average_precision"   # reduced for speed

df, _ = build_dataset()
tr = df[df.split == "train"]
N_ROWS = min(N_ROWS, len(tr))   # small data sets: use every training row
S = tr.sample(N_ROWS, random_state=SEED).sort_values("run_time")
X, y = S[FEATURES], S.bust.values
GAP = gap_runs(df)
cv = list(run_block_splits(S.run_time.values, n_splits=3, gap_runs=GAP))

LEARNING = [("Logistic Regression", lr), ("Bagging (Random Forest)", rf),
            ("Boosting (Gradient)", gb), ("Stacking ensemble (RF+GB+LR)", stack)]
# Grids skip the slowest settings (800 trees, depth 8, leaf size 1, 200 trees).
# (title, model, factory, pipeline param, values, note)
VALIDATION = [
    ("Gradient Boosting: tree depth", "Boosting (Gradient)", gb, "clf__max_depth", [1, 2, 3, 4, 6],
     "Deeper trees = more complex model"),
    ("Gradient Boosting: number of trees", "Boosting (Gradient)", gb, "clf__n_estimators",
     [25, 50, 100, 200, 400], "More boosting rounds = more complex model"),
    ("Gradient Boosting: learning rate", "Boosting (Gradient)", gb, "clf__learning_rate",
     [0.005, 0.02, 0.05, 0.1, 0.3, 1.0], "Larger steps = fits faster, overfits sooner"),
    ("Random Forest: minimum leaf size", "Bagging (Random Forest)", rf, "clf__min_samples_leaf",
     [3, 10, 20, 50, 150], "Smaller leaves = more complex model"),
    ("Random Forest: number of trees", "Bagging (Random Forest)", rf, "clf__n_estimators",
     [5, 10, 25, 50, 100], "More trees = lower variance, plateau expected"),
    ("Logistic Regression: C (inverse regularisation)", "Logistic Regression", lr, "clf__C",
     [0.0001, 0.001, 0.01, 0.1, 1, 10], "Larger C = weaker regularisation"),
]


def pack(a):
    return dict(mean=[float(v) for v in np.nanmean(a, 1)], std=[float(v) for v in np.nanstd(a, 1)])


# Must mirror learning_curve_holdout()'s 20% / GAP split.
_runs = np.sort(np.unique(S.run_time.values)); _nv = max(int(0.2 * len(_runs)), 1)
POOL_RATE = float(y[np.isin(S.run_time.values, _runs[:len(_runs) - _nv - GAP])].mean())   # learning-curve train pool
VAL_RATE = float(y[np.isin(S.run_time.values, _runs[-_nv:])].mean())                     # learning-curve validation window

PARTS = sys.argv[1:] or ["learning", "validation"]
result = dict(meta=dict(rows=N_ROWS, folds=len(cv), metric="PR-AUC",
                        cv=f"expanding window over forecast runs, {GAP}-run gap", gap_runs=GAP,
                        positive_rate=float(y.mean()), learning_train_rate=POOL_RATE,
                        learning_val_rate=VAL_RATE), learning=[], validation=[])
if OUT.exists():                       # keep the part that is not being recomputed
    old = json.loads(OUT.read_text())
    result["learning"], result["validation"] = old.get("learning", []), old.get("validation", [])
t0 = time.time()
def learning_curve_holdout(make, sizes, repeats=3):
    """Train on random subsets of the earliest runs; validate on the latest 20% (GAP runs apart).
    Returns (train, val, pool size); scores are (len(sizes), repeats)."""
    runs = np.sort(np.unique(S.run_time.values))
    n_val = max(int(0.2 * len(runs)), 1)
    val_idx = np.where(np.isin(S.run_time.values, runs[-n_val:]))[0]
    pool = np.where(np.isin(S.run_time.values, runs[:len(runs) - n_val - GAP]))[0]
    tr_s, va_s = np.full((len(sizes), repeats), np.nan), np.full((len(sizes), repeats), np.nan)
    for j in range(repeats):
        rng = np.random.RandomState(SEED + j)
        for k, n in enumerate(sizes):
            if n > len(pool):
                continue
            sub = np.sort(rng.choice(pool, n, replace=False))
            m = make_pipeline(make()).fit(X.iloc[sub], y[sub])
            tr_s[k, j] = average_precision_score(y[sub], m.predict_proba(X.iloc[sub])[:, 1])
            va_s[k, j] = average_precision_score(y[val_idx], m.predict_proba(X.iloc[val_idx])[:, 1])
    return tr_s, va_s, len(pool)


if "validation" in PARTS:
    result["validation"] = []
if "learning" in PARTS:
    result["learning"] = []
    _, _, pool_n = learning_curve_holdout(lr, [500], repeats=1)   # pool size only
    sizes = [s for s in (500, 1000, 2000, 4000, 8000, 16000) if s <= pool_n]
    for name, make in LEARNING:
        a, b, _ = learning_curve_holdout(make, sizes)
        result["learning"].append(dict(model=name, sizes=sizes, train=pack(a), val=pack(b)))
        print(f"learning curve  {name:30s} {time.time() - t0:5.0f}s", flush=True)
        json.dump(result, open(OUT, "w"))
if "validation" not in PARTS:
    VALIDATION = []
for title, name, make, param, values, note in VALIDATION:
    # rf() is already parallel; parallelise folds for the others.
    a, b = validation_curve(make_pipeline(make()), X, y, param_name=param, param_range=values,
                            cv=cv, scoring=SCORING, n_jobs=1 if make is rf else len(cv))
    result["validation"].append(dict(title=title, model=name, param=param.split("__", 1)[1],
                                     values=values, note=note, train=pack(a), val=pack(b)))
    print(f"validation curve {title:48s} {time.time() - t0:5.0f}s", flush=True)
    json.dump(result, open(OUT, "w"))
print("saved", OUT)
