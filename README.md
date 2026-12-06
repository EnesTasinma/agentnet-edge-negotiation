# agentnet: negotiation between AI agents at the mobile edge

> Network-Aware Application-Layer Coordination for AI Agents in Mobile Edge Networks.
> CSE 476/575 Mobile Communication Networks (Gebze Technical University), Fall 2026 course project.

![Deadline misses and p95 latency vs. number of agents](figures/fig_contention.png)

**When does it pay for agents to negotiate instead of just submitting work?** This repo
implements an application-layer protocol (capability ads, expiring offers, atomic
validate-and-reserve commit, cancel, local fallback) and compares it with direct submission
under the *same* placement policy, over emulated cellular links that replay real Mahimahi
LTE traces.

Main results (16 agents sharing one edge, 3 seeds):

| | queue-aware direct | negotiation + learned predictor |
|---|---|---|
| deadline miss rate | 18.6 % | **12.4 %** |
| p95 latency | 1,318 ms | **885 ms** |
| protocol traffic per task | 1.7 kB | 3.1 kB |

Negotiation is **not** always better: with a congested LTE uplink (held-out Verizon trace),
tight deadlines (300-400 ms) or an inaccurate predictor, the extra round trip costs more
than it saves. The conditions under which it pays off are the actual finding.

**Scope and limitations.** Compute is emulated with service-time models (no real classifier),
everything runs on one machine, there is one edge and one cloud, all agents follow the same
policy, and no radio/5G physical layer is modelled. Each configuration uses 3 seeds. Treat the
numbers as a study of protocol behaviour, not as measurements of a deployed system.

The code uses only the Python standard library (about 1,600 lines).

Authors: Ahmet Burak Çelebi, Emirhan Çalışkan, Hamdi Enes.

Independent mobile agents own image-classification tasks with deadlines. Edge and cloud
agents own limited compute capacity. Instead of simply submitting work, agents negotiate
through an application-layer protocol:

```
mobile                         edge / cloud
  |  GET /capability  ------->  |   CAPABILITY: tasks, capacity, queue, est. wait
  |  TASK_REQUEST     ------->  |   (task_id, budget_ms, payload size)
  |  <-------  OFFER / REJECT   |   OFFER: predicted completion, expires in valid_for_ms
  |  COMMIT + input   ------->  |   atomic: offer still valid? queue room? still fits budget?
  |  <-------  RESULT / REJECT  |   admitted work is reserved in the queue
  |  CANCEL           ------->  |   on timeout; late results are counted
```

Task offloading is the test application; the contribution is the coordination protocol.

## Requirements

Python 3.10+ and nothing else for the protocol and the experiments.
`pip3 install scikit-learn matplotlib` for the ML predictor (`+ml` policies) and plots.

## Quick start

Everything in one terminal (edge + cloud + 3 mobile agents, verbose message log):

```bash
python3 -m agentnet demo --policy negotiate --clients 3 --tasks 3
```

Separate processes, e.g. for the live demo in the presentation:

```bash
# terminal 1
python3 -m agentnet edge                    # http://127.0.0.1:8765
# terminal 2
python3 -m agentnet cloud                   # http://127.0.0.1:8766
# terminal 3
python3 -m agentnet mobile --policy negotiate --cloud http://127.0.0.1:8766 --tasks 3
python3 -m agentnet mobile --policy negotiate --rtt-ms 300 --tasks 3   # slow network
```

Stop the edge with `Ctrl+C` while a mobile agent runs to see the local fallback.

## Experiments

```bash
python3 -m agentnet experiment --clients-list 4 8 12 16 --seeds 1 2 3 \
        --tasks-per-client 20 --arrival bursty --tag bursty
python3 -m agentnet analyze results/bursty-*.csv
```

Every scenario parameter is a flag (`python3 -m agentnet experiment -h`), e.g.
`--rtt-ms`, `--up-mbps`, `--loss`, `--deadline-ms`, `--edge-capacity`, `--cap-interval-ms`,
`--up-trace traces/Verizon-LTE-short.up --down-trace traces/Verizon-LTE-short.down`.

Each run writes `results/<tag>-<time>.csv` (one row per task), a `.json` file with the
scenario and the edge/cloud counters (offers, rejects, expired offers, late results, ...),
a markdown summary and plots.

### Reproducing the paper

```bash
# 1. training data for the ML predictor (T-Mobile LTE trace, seed 101) and training
python3 -m agentnet experiment --policies edge heuristic negotiate --clients-list 6 12 16 \
   --seeds 101 --tasks-per-client 20 --interval-ms 500 --arrival bursty \
   --up-trace traces/TMobile-LTE-short.up --down-trace traces/TMobile-LTE-short.down \
   --out results/train --tag train
python3 -m agentnet train results/train/*-samples.csv        # -> models/edge_predictor.pkl

# 2. experiments (C = common options)
C="--tasks-per-client 15 --interval-ms 500 --arrival bursty --seeds 1 2 3"
P="local edge cloud heuristic negotiate negotiate+ml"
python3 -m agentnet experiment --policies $P --clients-list 4 8 12 16 $C --out results/e1 --tag contention
python3 -m agentnet experiment --policies $P --clients-list 8 16 $C --out results/e3 --tag lte-verizon \
   --up-trace traces/Verizon-LTE-short.up --down-trace traces/Verizon-LTE-short.down
for d in 300 400; do python3 -m agentnet experiment --policies edge cloud heuristic negotiate negotiate+ml \
   --clients-list 12 $C --deadline-ms $d --out results/e2 --tag deadline$d; done
python3 -m agentnet experiment --policies heuristic+adaptive negotiate+adaptive --clients-list 12 $C \
   --out results/e4 --tag adaptive

# 3. figures and summary.json for the paper
python3 scripts/make_figures.py results figures
```

### Validation with Linux tc-netem (Docker)

```bash
docker build -t agentnet .
docker run --rm --cap-add NET_ADMIN -v "$PWD/results:/app/results" agentnet
```

Runs the same single-client scenario with the application-level emulator and with the
kernel's tc-netem (delay, rate, 1 % loss) and prints both summaries.

### Policies

| policy | placement | how remote work is admitted |
|---|---|---|
| `local` | always on the device | — |
| `edge`, `cloud` | always remote | direct submission (`TASK_SUBMIT`) |
| `heuristic` | lowest predicted completion among local/edge/cloud, using the last `CAPABILITY` | direct submission |
| `negotiate` | same rule, using fresh `OFFER`s | `TASK_REQUEST → OFFER → COMMIT` |

`heuristic` vs `negotiate` is the main comparison: same placement policy, with and
without the negotiation protocol. Suffixes: `+ml` makes the edge use the learned
completion-time predictor (`models/edge_predictor.pkl`, not committed: regenerate it with step 1 of "Reproducing the paper", which takes a few minutes); `+adaptive` makes the mobile
agents adapt their `CAPABILITY` polling interval.

### Metrics

End-to-end latency (p50/p95, including negotiation and fallback), deadline miss rate,
fallback rate, where tasks ran, control bytes per task (protocol messages incl. HTTP
headers, plus each agent's share of `CAPABILITY` polling), total bytes per task.

## Network emulation

`agentnet/link.py` emulates each client's cellular link at the application level:
serialization at a constant rate or replayed from a Mahimahi trace, one-way delay,
jitter, and packet loss with retransmission timeouts. The cloud path adds a backhaul
delay. This runs on macOS. The `traces/` folder contains public Mahimahi LTE traces
(github.com/ravinet/mahimahi, see `traces/MAHIMAHI-COPYING`).

## Code map

| file | content |
|---|---|
| `agentnet/protocol.py` | message types and fields, encoding, byte accounting |
| `agentnet/server.py` | edge/cloud coordinator: queue, offers, atomic commit, cancel, status |
| `agentnet/mobile.py` | mobile agent: monitor / predict / execute, all policies |
| `agentnet/link.py` | cellular link emulator (rate or trace, delay, jitter, loss) |
| `agentnet/predictor.py` | scikit-learn completion-time predictor: training, error metrics |
| `scripts/netem_validate.sh`, `Dockerfile` | tc-netem validation in a Linux container |
| `scripts/make_figures.py` | paper figures and `figures/summary.json` |
| `agentnet/experiment.py` | multi-client trials and sweeps |
| `agentnet/analyze.py` | summary tables and plots |
| `tests/test_protocol.py` | protocol tests: `python3 -m unittest discover -s tests -v` |
| `legacy/prototype.py` | first single-client prototype (kept for reference) |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Code: MIT (see `LICENSE`). The LTE traces in `traces/` come from the
[Mahimahi](https://github.com/ravinet/mahimahi) project and keep their own GPL-3.0 licence
(`traces/MAHIMAHI-COPYING`).
