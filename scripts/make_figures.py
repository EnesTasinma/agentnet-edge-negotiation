"""Build the paper figures and tables from results/e1..e4.

    python3 scripts/make_figures.py results figures
"""

import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentnet import analyze  # noqa: E402
from agentnet.predictor import errors  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

STYLE = {
    "local": ("#7f7f7f", "o", "Always local"),
    "edge": ("#e69f00", "s", "Always edge (direct)"),
    "cloud": ("#56b4e9", "^", "Always cloud (direct)"),
    "heuristic": ("#d55e00", "D", "Queue-aware direct"),
    "negotiate": ("#009e73", "o", "Negotiation"),
    "negotiate+ml": ("#0072b2", "P", "Negotiation + ML"),
    "heuristic+adaptive": ("#cc79a7", "D", "Queue-aware direct, adaptive"),
    "negotiate+adaptive": ("#cc79a7", "o", "Negotiation, adaptive"),
}
ORDER = list(STYLE)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "font.family": "serif"})


def rows_of(pattern):
    paths = [p for p in glob.glob(os.path.join(RES, pattern)) if not p.endswith("-samples.csv")]
    return [r for p in sorted(paths) for r in analyze.load(p)]


def table(rows, by=("clients", "policy")):
    return analyze.summarize(rows, by=by)


def save(fig, name):
    if not fig.legends:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name.replace(".pdf", ".png")), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_json(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


summary = {}

# ---- E1: contention sweep -------------------------------------------------
e1 = table(rows_of("e1/*.csv"))
summary["e1"] = e1
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
for metric, ax, ylabel, scale in (("miss_rate", axes[0], "Deadline miss rate (%)", 100),
                                  ("p95_ms", axes[1], "p95 latency (ms)", 1)):
    for p in ORDER:
        pts = sorted((r["clients"], r[metric] * scale) for r in e1 if r["policy"] == p)
        if not pts:
            continue
        color, marker, label = STYLE[p]
        ax.plot(*zip(*pts), color=color, marker=marker, ms=3.5, lw=1.2, label=label)
    ax.set_xlabel("Mobile agents sharing the edge")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
axes[1].set_yscale("log")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02),
           frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_contention.pdf")

# ---- E2: deadline sweep (12 clients) -------------------------------------
e2_rows = rows_of("e2/*.csv") + [r for r in rows_of("e1/*.csv")
                                  if r["clients"] == 12 and r["policy"] not in ("local",)]
e2 = table(e2_rows, by=("deadline_ms", "policy"))
summary["e2"] = e2
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for p in ORDER:
    pts = sorted((r["deadline_ms"], r["miss_rate"] * 100) for r in e2 if r["policy"] == p)
    if pts:
        color, marker, label = STYLE[p]
        ax.plot(*zip(*pts), color=color, marker=marker, ms=3.5, lw=1.2, label=label)
ax.set_xlabel("Task deadline (ms)")
ax.set_ylabel("Deadline miss rate (%)")
ax.set_xticks([300, 400, 500])
ax.grid(alpha=0.3)
ax.legend()
save(fig, "fig_deadline.pdf")

# ---- E3: held-out LTE trace -----------------------------------------------
e3 = table(rows_of("e3/*.csv"))
summary["e3"] = e3
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
clients = sorted({r["clients"] for r in e3})
policies = [p for p in ORDER if any(r["policy"] == p for r in e3)]
width = 0.8 / max(1, len(policies))
for metric, ax, ylabel, scale in (("miss_rate", axes[0], "Deadline miss rate (%)", 100),
                                  ("p95_ms", axes[1], "p95 latency (ms)", 1)):
    for i, p in enumerate(policies):
        ys = [next((r[metric] * scale for r in e3 if r["policy"] == p and r["clients"] == c), 0)
              for c in clients]
        xs = [j + (i - (len(policies) - 1) / 2) * width for j in range(len(clients))]
        ax.bar(xs, ys, width, color=STYLE[p][0], label=STYLE[p][2])
    ax.set_xticks(range(len(clients)))
    ax.set_xticklabels([f"{c} agents" for c in clients])
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, axis="y")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02),
           frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_lte.pdf")

# ---- ML prediction error on held-out runs ----------------------------------
samples = []
for path in glob.glob(os.path.join(RES, "e1/*-samples.csv")) + \
        glob.glob(os.path.join(RES, "e3/*-samples.csv")):
    with open(path) as f:
        samples.extend(r for r in csv.DictReader(f) if r["policy"] == "negotiate+ml")
err = {"analytic": errors(samples, "analytic_ms"), "ml": errors(samples, "ml_ms")}
by_trace = {}
for trace in sorted({r["trace"] for r in samples}):
    sub = [r for r in samples if r["trace"] == trace]
    by_trace[trace or "constant-rate"] = {"analytic": errors(sub, "analytic_ms"),
                                          "ml": errors(sub, "ml_ms")}
summary["prediction_error"] = {"all": err, "by_trace": by_trace}
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for col, label, color in (("analytic_ms", "Analytic estimator", "#d55e00"),
                          ("ml_ms", "Gradient-boosted model", "#0072b2")):
    e = sorted(abs(float(r[col]) - float(r["actual_ms"])) for r in samples if r[col] != "")
    if e:
        ax.plot(e, [i / len(e) for i in range(1, len(e) + 1)], color=color, lw=1.4, label=label)
ax.set_xlabel("Absolute error of completion-time prediction (ms)")
ax.set_ylabel("CDF")
ax.set_xlim(left=0)
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
save(fig, "fig_prediction.pdf")

# ---- E4: adaptive messaging -------------------------------------------------
e4_rows = rows_of("e4/*.csv") + [r for r in rows_of("e1/*.csv") if r["clients"] == 12
                                  and r["policy"] in ("heuristic", "negotiate")]
summary["e4"] = table(e4_rows, by=("policy",))

# ---- coordinator counters ---------------------------------------------------
counters = {}
for path in glob.glob(os.path.join(RES, "e1/*.json")):
    meta = json.load(open(path))
    for t in meta["trials"]:
        key = f"{t['policy']}@{t['clients']}"
        c = counters.setdefault(key, {})
        for k, v in t["servers"]["edge"].items():
            c[k] = max(c.get(k, 0), v) if k == "max_queue_seen" else c.get(k, 0) + v
summary["edge_counters_e1"] = counters

write_json("summary.json", summary)
print(json.dumps(summary["prediction_error"], indent=1))
print("figures written to", OUT)
