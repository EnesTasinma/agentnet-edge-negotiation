"""Summarize experiment CSVs: latency percentiles, deadline misses, bytes.

Standard library only. Plots are drawn with matplotlib when it is installed.
"""

import csv
import os
import statistics
from collections import defaultdict

POLICY_ORDER = ["local", "edge", "cloud", "heuristic", "negotiate"]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("latency_ms", "deadline_ms", "overhead_share_bytes"):
            r[k] = float(r[k])
        for k in ("control_bytes", "payload_bytes", "messages", "clients", "seed"):
            r[k] = int(r[k])
        r["met"] = r["met"] == "True"
        r["fallback"] = r["fallback"] == "True"
    return rows


def pct(values, q):
    values = sorted(values)
    if not values:
        return float("nan")
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(rows, by=("clients", "policy")):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in by)].append(r)
    table = []
    for key, rs in groups.items():
        lat = [r["latency_ms"] for r in rs]
        n = len(rs)
        # Per-seed miss rates give a spread across repeated runs.
        per_seed = defaultdict(list)
        for r in rs:
            per_seed[r["seed"]].append(r["met"])
        seed_miss = [1 - sum(v) / len(v) for v in per_seed.values()]
        control = [r["control_bytes"] + r["overhead_share_bytes"] for r in rs]
        table.append({
            **dict(zip(by, key)),
            "tasks": n,
            "p50_ms": pct(lat, 0.5),
            "p95_ms": pct(lat, 0.95),
            "miss_rate": 1 - sum(r["met"] for r in rs) / n,
            "miss_sd": statistics.pstdev(seed_miss) if len(seed_miss) > 1 else 0.0,
            "fallback_rate": sum(r["fallback"] for r in rs) / n,
            "edge_share": sum(r["executed_at"] == "edge" for r in rs) / n,
            "cloud_share": sum(r["executed_at"] == "cloud" for r in rs) / n,
            "local_share": sum(r["executed_at"] == "local" for r in rs) / n,
            "control_B": statistics.mean(control),
            "total_B": statistics.mean(c + r["payload_bytes"] for c, r in zip(control, rs)),
        })
    def order(row):
        policy = row.get("policy")
        return tuple(row[k] for k in by if k != "policy") + (
            POLICY_ORDER.index(policy) if policy in POLICY_ORDER else 99,)
    return sorted(table, key=order)


def markdown(table):
    cols = list(table[0].keys())
    fmt = {
        "p50_ms": "{:.0f}", "p95_ms": "{:.0f}", "miss_rate": "{:.1%}", "miss_sd": "{:.1%}",
        "fallback_rate": "{:.1%}", "edge_share": "{:.0%}", "cloud_share": "{:.0%}",
        "local_share": "{:.0%}", "control_B": "{:.0f}", "total_B": "{:.0f}",
    }
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table:
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def plot(table, out_prefix):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return []
    policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in table)]
    clients = sorted({r["clients"] for r in table})
    paths = []
    for metric, ylabel, scale in (("miss_rate", "Deadline miss rate (%)", 100),
                                  ("p95_ms", "p95 end-to-end latency (ms)", 1),
                                  ("control_B", "Control bytes per task", 1)):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for p in policies:
            ys = [next((r[metric] * scale for r in table
                        if r["policy"] == p and r["clients"] == c), float("nan")) for c in clients]
            ax.plot(clients, ys, marker="o", label=p)
        ax.set_xlabel("Number of mobile agents")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = f"{out_prefix}-{metric}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def main(paths, out=None):
    rows = [r for p in paths for r in load(p)]
    table = summarize(rows)
    text = markdown(table)
    print(text)
    out = out or os.path.splitext(paths[0])[0]
    with open(out + "-summary.md", "w") as f:
        f.write(text + "\n")
    for p in plot(table, out):
        print("wrote", p)
    return table
