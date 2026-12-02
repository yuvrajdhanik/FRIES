"""Train and evaluate the bust model.  Run: python train.py

Writes models/bust_model.joblib, reports/ and data/processed/, then runs curves.py.
"""
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                            confusion_matrix, f1_score, precision_recall_curve,
                            precision_score, recall_score, roc_auc_score)

from core import (FEATURES, LIVE_DAYS, MODEL, build_dataset, cities_from, gap_runs, make_pipeline,
                  run_block_splits, save_archive)
from models import CANDIDATES, SEED, STACK_NAME

warnings.filterwarnings("ignore")
REPORTS = MODEL.parent.parent / "reports"
REPORTS.mkdir(exist_ok=True)
N_COMPARE = 12000       # rows for the model comparison
MAX_FIT_ROWS = 300_000  # cap on rows for the final fit
T0 = time.time()

# ---------------------------------------------------------------- 1. data
df, ref = build_dataset()
tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
print(f"data: {df.city.nunique()} cities, {df.run_time.nunique()} runs ({df.run_time.min():%Y-%m-%d} to "
      f"{df.run_time.max():%Y-%m-%d}), {len(df):,} rows")
print(f"rows train/val/test: {len(tr):,}/{len(va):,}/{len(te):,}   bust rate train {tr.bust.mean():.3f}", flush=True)
HORIZON_H = int(df.lead_hours.max()) + 1
print(f"training horizon: {HORIZON_H} h per run = Day 0 to Day +{(HORIZON_H - 1) // 24}", flush=True)
if HORIZON_H < LIVE_DAYS * 24:
    print(f"WARNING: the live forecast covers Day 0 to Day +{LIVE_DAYS - 1} ({LIVE_DAYS * 24} h) but your training runs "
          f"stop at {HORIZON_H} h. The last live days would be extrapolated, not learned. Re-download the forecast runs "
          f"with {LIVE_DAYS * 24} hourly steps (and the observations up to 11 days after the last run) and retrain.",
          file=sys.stderr, flush=True)

# ---------------------------------------------------------------- 2. model comparison
def sample(frame, n_rows):
    return frame.sample(min(n_rows, len(frame)), random_state=SEED).sort_values("run_time")


cmp = sample(tr, N_COMPARE)
Xc, yc = cmp[FEATURES], cmp.bust.values
GAP = gap_runs(df)         # runs skipped between train and validation
splits = list(run_block_splits(cmp.run_time.values, n_splits=3, gap_runs=GAP))
rows = []
for name, make in CANDIDATES.items():
    auc, ap, br = [], [], []
    for i_tr, i_va in splits:
        m = make_pipeline(make()).fit(Xc.iloc[i_tr], yc[i_tr])
        s_ = m.predict_proba(Xc.iloc[i_va])[:, 1]
        auc.append(roc_auc_score(yc[i_va], s_)); ap.append(average_precision_score(yc[i_va], s_))
        br.append(brier_score_loss(yc[i_va], s_))
    rows.append(dict(model=name, roc_auc=np.mean(auc), pr_auc=np.mean(ap), brier=np.mean(br)))
    print(f"  {name:30s} ROC-AUC {rows[-1]['roc_auc']:.3f}  PR-AUC {rows[-1]['pr_auc']:.3f}  "
          f"Brier {rows[-1]['brier']:.4f}", flush=True)
pd.DataFrame(rows).to_csv(REPORTS / "ensemble_comparison.csv", index=False)
best = STACK_NAME          # the stack is always deployed; the comparison is for the report

# ---------------------------------------------------------------- 3. final fit and test metrics
tr = tr.sort_values("run_time")
fit = tr if len(tr) <= MAX_FIT_ROWS else tr.sample(MAX_FIT_ROWS, random_state=SEED).sort_values("run_time")
print(f"final fit on {len(fit):,} of {len(tr):,} training rows ...", flush=True)
model = make_pipeline(CANDIDATES[best]()).fit(fit[FEATURES], fit.bust)
print(f"trained in {(time.time() - T0) / 60:.1f} min so far", flush=True)
pv = model.predict_proba(va[FEATURES])[:, 1]
prec, rec, thr = precision_recall_curve(va.bust, pv)
f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
threshold = float(thr[np.argmax(f1[:-1])])          # picked on validation, not test

p = model.predict_proba(te[FEATURES])[:, 1]
yhat = (p >= threshold).astype(int)
base = te.lead_day.map(tr.groupby("lead_day").bust.mean()).values
metrics = dict(
    model=best,
    threshold=threshold, base_rate_test=float(te.bust.mean()),
    accuracy=accuracy_score(te.bust, yhat), precision=precision_score(te.bust, yhat),
    recall=recall_score(te.bust, yhat), f1=f1_score(te.bust, yhat),
    roc_auc=roc_auc_score(te.bust, p), pr_auc=average_precision_score(te.bust, p),
    brier=brier_score_loss(te.bust, p), brier_lead_day_baseline=brier_score_loss(te.bust, base),
    roc_auc_lead_day_baseline=roc_auc_score(te.bust, base),
    confusion_matrix=confusion_matrix(te.bust, yhat).tolist())
for k, v in metrics.items():
    print(f"  {k}: {v}")
json.dump(metrics, open(REPORTS / "test_metrics.json", "w"), indent=1)

# reliability.csv: predicted vs observed bust rate per decile
rel = pd.DataFrame(dict(p=p, y=te.bust.values))
rel["bin"] = pd.qcut(rel.p, 10, duplicates="drop")
rel_tbl = rel.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
rel_tbl.to_csv(REPORTS / "reliability.csv")
print(rel_tbl.round(3))

# ---------------------------------------------------------------- 4. save
# Bundle keys are read by core.py and app.py: renaming one breaks the dashboard.
bundle = dict(model=model, ref=ref, medians=tr[FEATURES].median(), threshold=threshold,
              base_rate=float(pd.concat([tr, va]).bust.mean()), name=best,
              cities=cities_from(df), fit_rows=len(fit), horizon_hours=HORIZON_H)      # cities drive the live fetch
MODEL.parent.mkdir(exist_ok=True)
joblib.dump(bundle, MODEL)
save_archive(bundle)   # latest_run.csv for the archived view
print("saved", MODEL)

# ---------------------------------------------------------------- 5. learning + validation curves
# Separate process: curves.py runs at import time.
print("running curves.py (learning + validation curves, it takes a looooooong time so kick back relax and have a coffee/or fries(pun intended)) ...", flush=True)
try:
    subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("curves.py"))], check=True)
except subprocess.CalledProcessError as e:
    print(f"curves.py failed (exit code {e.returncode}). The model and reports above are saved; "
        "fix the error and run `python curves.py` on its own.", file=sys.stderr)
    raise SystemExit(e.returncode)
print("saved", MODEL.parent.parent / "reports" / "curves.json")
