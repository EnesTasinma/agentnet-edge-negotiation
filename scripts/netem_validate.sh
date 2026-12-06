#!/usr/bin/env bash
# Run the same scenario twice inside a Linux container:
#   1. "app":   network conditions applied by agentnet/link.py (as on macOS)
#   2. "netem": agentnet's emulator switched off, the kernel applies the same
#               delay / rate / loss to every packet with tc-netem
# and print both summaries side by side.
#
# Usage on the Mac, from the project folder:
#   docker build -t agentnet .
#   docker run --rm --cap-add NET_ADMIN -v "$PWD/results:/app/results" agentnet
set -euo pipefail

RTT_MS=${RTT_MS:-40}          # round-trip time
RATE_MBIT=${RATE_MBIT:-12}    # same rate in both directions (loopback)
LOSS=${LOSS:-1}               # packet loss, percent
# One mobile agent: on loopback every flow shares one tc queue, whereas the
# application-level emulator gives each client its own access link. With a
# single client both set-ups model the same path, so the comparison checks
# the link model itself (delay, serialization, loss + TCP retransmission).
CLIENTS=${CLIENTS:-1}
POLICIES=${POLICIES:-"edge negotiate"}
COMMON="--policies $POLICIES --clients-list $CLIENTS --seeds 1 2 3 --tasks-per-client 40
        --interval-ms 500 --arrival poisson --out results/netem"
HALF=$((RTT_MS / 2))

# Ethernet-sized packets on loopback so per-packet loss behaves like a real link.
ip link set dev lo mtu 1500

echo "== 1/2 application-level emulation (rtt=${RTT_MS}ms rate=${RATE_MBIT}Mbit loss=${LOSS}%)"
python3 -m agentnet experiment $COMMON --tag app \
    --rtt-ms "$RTT_MS" --up-mbps "$RATE_MBIT" --down-mbps "$RATE_MBIT" \
    --jitter-ms 0 --loss "$(python3 -c "print($LOSS/100)")"

echo "== 2/2 kernel tc-netem on loopback"
tc qdisc add dev lo root netem delay "${HALF}ms" rate "${RATE_MBIT}mbit" loss "${LOSS}%"
tc qdisc show dev lo
trap 'tc qdisc del dev lo root 2>/dev/null || true' EXIT
python3 -m agentnet experiment $COMMON --tag netem \
    --rtt-ms 0 --up-mbps 100000 --down-mbps 100000 --jitter-ms 0 --loss 0

echo
echo "== comparison (same scenario, two emulators)"
python3 - <<'PY'
import glob
from agentnet import analyze
for tag in ("app", "netem"):
    path = sorted(p for p in glob.glob(f"results/netem/{tag}-*.csv") if "samples" not in p)[-1]
    for row in analyze.summarize(analyze.load(path), by=("policy",)):
        print(f"{tag:6s} {row['policy']:10s} p50={row['p50_ms']:6.0f} ms  "
              f"p95={row['p95_ms']:6.0f} ms  miss={row['miss_rate']:6.1%}  "
              f"control={row['control_B']:5.0f} B/task")
PY
