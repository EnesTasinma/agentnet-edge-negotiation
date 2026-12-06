"""Learned completion-time predictor for the edge coordinator (scikit-learn).

The coordinator logs, for every admitted job, the queue state it saw at
admission (features), its analytic prediction and the measured time from
admission to result. A gradient-boosted regression model is trained on runs
that use one set of traces and seeds, and evaluated on held-out runs.

The analytic estimator assumes nominal service times and independent
workers. The learned model can also capture effects the analytic model
leaves out, such as jobs slowing each other down on a shared accelerator.
"""

import csv
import math
import pickle
import random

FEATURES = ["queue_len", "running", "capacity", "queued_work_ms",
            "running_remaining_ms", "own_compute_ms", "analytic_ms"]


class Predictor:
    def __init__(self, model):
        self.model = model

    def predict(self, features):
        row = [[float(features[k]) for k in FEATURES]]
        return float(self.model.predict(row)[0])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return cls(pickle.load(f))


def load_samples(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    return rows


def errors(rows, column):
    errs = [abs(float(r[column]) - float(r["actual_ms"])) for r in rows if r[column] != ""]
    if not errs:
        return {}
    errs.sort()
    return {"n": len(errs), "mae_ms": sum(errs) / len(errs),
            "p95_abs_err_ms": errs[int(0.95 * (len(errs) - 1))],
            "rmse_ms": math.sqrt(sum(e * e for e in errs) / len(errs))}


def train(sample_paths, out_path, seed=0):
    from sklearn.ensemble import GradientBoostingRegressor

    rows = load_samples(sample_paths)
    random.Random(seed).shuffle(rows)
    split = int(0.8 * len(rows))
    fit, val = rows[:split], rows[split:]
    X = [[float(r[k]) for k in FEATURES] for r in fit]
    y = [float(r["actual_ms"]) for r in fit]
    model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                      loss="huber", random_state=seed)
    model.fit(X, y)
    predictor = Predictor(model)
    predictor.save(out_path)
    for r in val:
        r["ml_ms"] = predictor.predict(r)
    report = {"train_samples": len(fit), "validation_samples": len(val),
              "analytic": errors(val, "analytic_ms"), "ml": errors(val, "ml_ms")}
    return predictor, report
