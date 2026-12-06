"""Run multi-client experiments and write one CSV row per task.

One trial = one edge coordinator + one cloud coordinator + N mobile agents,
all using the same placement policy, started together. Every mobile agent
has its own emulated cellular link (constant-rate or Mahimahi trace); the
edge capacity is shared, which is where contention appears.
"""

import csv
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field, fields

from .link import Link, load_mahimahi_trace
from .mobile import Endpoint, MobileAgent
from .server import Coordinator, CoordinatorServer


@dataclass
class Scenario:
    policy: str = "negotiate"
    clients: int = 4
    tasks_per_client: int = 20
    interval_ms: float = 600.0        # mean task inter-arrival time per client
    arrival: str = "poisson"           # poisson | bursty
    burst_size: int = 4
    deadline_ms: float = 500.0
    payload_bytes: int = 40_000        # mean input size
    payload_cv: float = 0.4            # input size variability (lognormal)
    local_ms: float = 280.0            # mean on-device compute for a 40 kB input
    # edge
    edge_capacity: int = 2
    edge_compute_ms: float = 90.0
    edge_max_queue: int = 16
    edge_interference: float = 0.35    # slowdown per co-running job (shared GPU)
    ml_model: str = ""                 # used by policies with the +ml suffix
    offer_valid_ms: float = 500.0      # must cover RTT + upload of the input
    # cloud
    cloud_capacity: int = 16
    cloud_compute_ms: float = 60.0
    cloud_backhaul_ms: float = 60.0    # extra one-way delay edge -> cloud
    # cellular access link of each client
    rtt_ms: float = 40.0
    up_mbps: float = 12.0
    down_mbps: float = 40.0
    jitter_ms: float = 5.0
    loss: float = 0.0
    up_trace: str = ""                 # Mahimahi trace files (optional)
    down_trace: str = ""
    cap_interval_ms: float = 500.0
    seed: int = 0
    label: str = ""

    @classmethod
    def from_dict(cls, data):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def parse_policy(name):
    """'negotiate+ml+adaptive' -> ('negotiate', {'ml', 'adaptive'})"""
    base, *flags = name.split("+")
    return base, set(flags)


def run_trial(sc, verbose=False):
    rng = random.Random(sc.seed)
    base_policy, flags = parse_policy(sc.policy)
    predictor = None
    if "ml" in flags:
        from .predictor import Predictor
        predictor = Predictor.load(sc.ml_model or "models/edge_predictor.pkl")
    edge = CoordinatorServer(Coordinator("edge", sc.edge_capacity, sc.edge_compute_ms,
                                         max_queue=sc.edge_max_queue,
                                         offer_valid_ms=sc.offer_valid_ms,
                                         seed=rng.random(), predictor=predictor,
                                         interference=sc.edge_interference))
    cloud = CoordinatorServer(Coordinator("cloud", sc.cloud_capacity, sc.cloud_compute_ms,
                                          max_queue=sc.cloud_capacity * 8,
                                          offer_valid_ms=sc.offer_valid_ms,
                                          seed=rng.random()))
    edge.start_background()
    cloud.start_background()
    up_trace = load_mahimahi_trace(sc.up_trace) if sc.up_trace else None
    down_trace = load_mahimahi_trace(sc.down_trace) if sc.down_trace else None

    agents = []
    for i in range(sc.clients):
        link = Link.build(sc.rtt_ms, sc.up_mbps, sc.down_mbps, sc.jitter_ms, sc.loss,
                          up_trace, down_trace, seed=rng.random())
        endpoints = [Endpoint("edge", edge.url), Endpoint("cloud", cloud.url, sc.cloud_backhaul_ms)]
        agents.append(MobileAgent(f"m{i}", base_policy, endpoints, link, sc.deadline_ms,
                                  sc.payload_bytes, sc.local_ms,
                                  cap_interval_ms=sc.cap_interval_ms,
                                  seed=rng.random(), verbose=verbose,
                                  payload_cv=sc.payload_cv, adaptive="adaptive" in flags))

    start_at = time.monotonic() + 0.3
    threads = [threading.Thread(target=a.run, kwargs={
        "n_tasks": sc.tasks_per_client, "interval_ms": sc.interval_ms,
        "arrival": sc.arrival, "burst_size": sc.burst_size, "start_at": start_at})
        for a in agents]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    duration = time.time() - t0
    time.sleep(0.2)  # let CANCELs and late results settle

    records = [r for a in agents for r in a.records]
    overhead = sum(a.overhead.control_bytes for a in agents)
    for r in records:
        r["policy"] = sc.policy
        r["overhead_share_bytes"] = round(overhead / max(1, len(records)), 1)
    servers = {"edge": edge.coordinator.snapshot_stats(),
               "cloud": cloud.coordinator.snapshot_stats(),
               "duration_s": round(duration, 2),
               "edge_samples": list(edge.coordinator.samples)}
    edge.stop()
    cloud.stop()
    return records, servers


def run_sweep(base, policies, clients_list, seeds, out_dir, tag="sweep", verbose=False):
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    csv_path = os.path.join(out_dir, f"{tag}-{stamp}.csv")
    meta_path = os.path.join(out_dir, f"{tag}-{stamp}.json")
    meta = {"base": asdict(base), "trials": []}
    writer = None
    samples_path = os.path.join(out_dir, f"{tag}-{stamp}-samples.csv")
    sample_writer = None
    sf = open(samples_path, "w", newline="")
    with open(csv_path, "w", newline="") as f:
        for seed in seeds:
            for clients in clients_list:
                for policy in policies:
                    sc = Scenario(**{**asdict(base), "policy": policy,
                                     "clients": clients, "seed": seed})
                    records, servers = run_trial(sc, verbose=verbose)
                    for sample in servers.pop("edge_samples"):
                        row = {"policy": policy, "clients": clients, "seed": seed,
                               "trace": os.path.basename(sc.up_trace), **sample}
                        if sample_writer is None:
                            sample_writer = csv.DictWriter(sf, fieldnames=list(row.keys()))
                            sample_writer.writeheader()
                        sample_writer.writerow(row)
                    sf.flush()
                    meta["trials"].append({"policy": policy, "clients": clients,
                                           "seed": seed, "servers": servers})
                    for r in records:
                        row = {"label": sc.label, "clients": clients, "seed": seed,
                               "arrival": sc.arrival, "trace": os.path.basename(sc.up_trace),
                               **r}
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                    met = sum(r["met"] for r in records) / max(1, len(records))
                    print(f"  seed={seed} clients={clients:>2} {policy:<9} "
                          f"tasks={len(records):>3} met={met:6.1%} "
                          f"edge_max_q={servers['edge']['max_queue_seen']} "
                          f"({servers['duration_s']} s)", flush=True)
    sf.close()
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return csv_path
