"""Command-line entry point.

  python3 -m agentnet edge  [--port 8765]          start an edge coordinator
  python3 -m agentnet cloud [--port 8766]          start a cloud coordinator
  python3 -m agentnet mobile --policy negotiate    run one mobile agent (demo)
  python3 -m agentnet demo                         everything in one terminal
  python3 -m agentnet experiment ...               multi-client sweep -> CSV
  python3 -m agentnet analyze results/x.csv        summary table + plots
"""

import argparse
import sys
from dataclasses import fields

from . import analyze
from .experiment import Scenario, run_sweep, run_trial
from .link import Link, load_mahimahi_trace
from .mobile import POLICIES, Endpoint, MobileAgent
from .server import Coordinator, CoordinatorServer


def serve(args, name):
    coord = Coordinator(name, args.capacity, args.compute_ms, max_queue=args.max_queue,
                        offer_valid_ms=args.offer_valid_ms)
    server = CoordinatorServer(coord, args.host, args.port)
    print(f"{name} coordinator at {server.url} | capacity={args.capacity} "
          f"compute={args.compute_ms:g} ms | max_queue={args.max_queue}", flush=True)
    coord.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("\nstats:", coord.snapshot_stats())


def mobile(args):
    link = Link.build(args.rtt_ms, args.up_mbps, args.down_mbps, args.jitter_ms, args.loss,
                      load_mahimahi_trace(args.up_trace) if args.up_trace else None,
                      load_mahimahi_trace(args.down_trace) if args.down_trace else None,
                      seed=args.seed)
    endpoints = [Endpoint("edge", args.edge)]
    if args.cloud:
        endpoints.append(Endpoint("cloud", args.cloud, args.cloud_backhaul_ms))
    agent = MobileAgent(args.id, args.policy, endpoints, link, args.deadline_ms,
                        args.payload_bytes, args.local_ms, seed=args.seed, verbose=True)
    if args.policy in ("heuristic", "negotiate"):
        agent.poll_capabilities()
    for i in range(args.tasks):
        agent.run_task(f"{args.id}-t{i}")
        print()


def demo(args):
    sc = Scenario(policy=args.policy, clients=args.clients, tasks_per_client=args.tasks,
                  interval_ms=args.interval_ms, deadline_ms=args.deadline_ms, seed=args.seed)
    records, servers = run_trial(sc, verbose=True)
    met = sum(r["met"] for r in records)
    print(f"\n{met}/{len(records)} tasks met the {sc.deadline_ms:g} ms deadline")
    print("edge:", servers["edge"])


def experiment(args):
    overrides = {}
    for f in fields(Scenario):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = value
    base = Scenario(**overrides)
    print(f"Running {len(args.policies)} policies x {len(args.clients_list)} client counts x "
          f"{len(args.seeds)} seeds")
    path = run_sweep(base, args.policies, args.clients_list, args.seeds, args.out, args.tag)
    print("wrote", path)
    analyze.main([path])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m agentnet")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, port, cap, compute, queue in (("edge", 8765, 2, 90.0, 16),
                                            ("cloud", 8766, 16, 60.0, 128)):
        p = sub.add_parser(name, help=f"start a {name} coordinator")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=port)
        p.add_argument("--capacity", type=int, default=cap)
        p.add_argument("--compute-ms", type=float, default=compute)
        p.add_argument("--max-queue", type=int, default=queue)
        p.add_argument("--offer-valid-ms", type=float, default=500.0)

    p = sub.add_parser("mobile", help="run one mobile agent with verbose message log")
    p.add_argument("--id", default="m0")
    p.add_argument("--policy", choices=POLICIES, default="negotiate")
    p.add_argument("--edge", default="http://127.0.0.1:8765")
    p.add_argument("--cloud", default="")
    p.add_argument("--cloud-backhaul-ms", type=float, default=60.0)
    p.add_argument("--tasks", type=int, default=3)
    p.add_argument("--deadline-ms", type=float, default=500.0)
    p.add_argument("--payload-bytes", type=int, default=40_000)
    p.add_argument("--local-ms", type=float, default=280.0)
    p.add_argument("--rtt-ms", type=float, default=40.0)
    p.add_argument("--up-mbps", type=float, default=12.0)
    p.add_argument("--down-mbps", type=float, default=40.0)
    p.add_argument("--jitter-ms", type=float, default=5.0)
    p.add_argument("--loss", type=float, default=0.0)
    p.add_argument("--up-trace", default="")
    p.add_argument("--down-trace", default="")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("demo", help="edge + cloud + several agents in one process")
    p.add_argument("--policy", choices=POLICIES, default="negotiate")
    p.add_argument("--clients", type=int, default=3)
    p.add_argument("--tasks", type=int, default=3)
    p.add_argument("--interval-ms", type=float, default=300.0)
    p.add_argument("--deadline-ms", type=float, default=500.0)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("experiment", help="multi-client sweep, writes CSV + summary")
    p.add_argument("--policies", nargs="+", default=list(POLICIES),
                   help="local edge cloud heuristic negotiate; add +ml / +adaptive, "
                        "e.g. negotiate+ml")
    p.add_argument("--clients-list", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="sweep")
    for f in fields(Scenario):
        if f.name in ("policy", "clients", "seed"):
            continue
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(f.default),
                       default=None)

    p = sub.add_parser("train", help="train the ML predictor from *-samples.csv files")
    p.add_argument("samples", nargs="+")
    p.add_argument("--out", default="models/edge_predictor.pkl")

    p = sub.add_parser("analyze", help="summarize one or more result CSVs")
    p.add_argument("csv", nargs="+")
    p.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.cmd in ("edge", "cloud"):
        serve(args, args.cmd)
    elif args.cmd == "mobile":
        mobile(args)
    elif args.cmd == "demo":
        demo(args)
    elif args.cmd == "experiment":
        experiment(args)
    elif args.cmd == "train":
        import json, os
        from .predictor import train
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        _, report = train(args.samples, args.out)
        print(json.dumps(report, indent=2))
        print("wrote", args.out)
    elif args.cmd == "analyze":
        analyze.main(args.csv, args.out)


if __name__ == "__main__":
    sys.exit(main())
