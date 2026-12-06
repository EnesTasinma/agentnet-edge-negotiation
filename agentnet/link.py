"""Application-level emulation of a mobile client's cellular link.

Each mobile agent owns one Link with an uplink and a downlink Direction.
A Direction models, in order:

  1. serialization: the message waits until the link is free, then takes
     size / rate seconds. The rate is either constant or replayed from a
     Mahimahi trace (one line per 1500-byte delivery opportunity, in ms).
  2. propagation: a fixed one-way delay plus optional uniform jitter.
  3. loss: each packet is lost with probability `loss`; a lost message is
     retransmitted after a retransmission timeout (RTO doubles each time).

The emulator returns how long the sender should wait before the message is
considered delivered; the agent sleeps for that long. This runs on macOS,
Linux and Windows. On Linux, the same scenarios can instead be applied with
tc-netem (see scripts/netem_validate.sh), which this module mirrors.
"""

import bisect
import random
import threading
import time

MTU = 1500


def load_mahimahi_trace(path):
    with open(path) as f:
        stamps = [int(line) for line in f if line.strip()]
    if not stamps:
        raise ValueError(f"empty trace: {path}")
    return stamps


def trace_mean_mbps(stamps):
    period_ms = max(stamps[-1], 1)
    return len(stamps) * MTU * 8 / (period_ms / 1000) / 1e6


class Direction:
    def __init__(self, rate_mbps=10.0, delay_ms=20.0, jitter_ms=0.0, loss=0.0,
                 trace=None, rto_ms=200.0, rng=None):
        self.rate_bps = rate_mbps * 1e6
        self.delay_s = delay_ms / 1000
        self.jitter_s = jitter_ms / 1000
        self.loss = loss
        self.rto_s = rto_ms / 1000
        self.trace = trace
        self.rng = rng or random.Random()
        self.lock = threading.Lock()
        self.busy_until = 0.0
        self.epoch = time.monotonic()
        if trace:
            self.period_ms = max(trace[-1], 1)
            # Start each client at a random point of the trace.
            self.offset_ms = self.rng.uniform(0, self.period_ms)

    def _trace_finish(self, start_s, packets):
        """Time when `packets` delivery opportunities after start_s have passed."""
        t_ms = (start_s - self.epoch) * 1000 + self.offset_ms
        n = len(self.trace)
        cycle, within = divmod(t_ms, self.period_ms)
        first = int(cycle) * n + bisect.bisect_left(self.trace, within)
        last = first + packets - 1
        c, i = divmod(last, n)
        finish_ms = c * self.period_ms + self.trace[i]
        return self.epoch + (finish_ms - self.offset_ms) / 1000

    def send(self, nbytes):
        """Reserve the link for nbytes; return seconds until delivery."""
        packets = max(1, -(-nbytes // MTU))
        with self.lock:
            t = time.monotonic()
            start = max(t, self.busy_until)
            if self.trace:
                finish = self._trace_finish(start, packets)
            else:
                finish = start + nbytes * 8 / self.rate_bps
            self.busy_until = finish
            serialization_s = finish - start
            delay = finish - t + self.delay_s
            if self.jitter_s:
                delay += self.rng.uniform(0, self.jitter_s)
            rto = self.rto_s
            p_msg_lost = 1 - (1 - self.loss) ** packets
            while self.loss and self.rng.random() < p_msg_lost:
                delay += rto
                rto *= 2
        return delay, serialization_s

    def mean_rate_bps(self):
        if self.trace:
            return trace_mean_mbps(self.trace) * 1e6
        return self.rate_bps


class Link:
    def __init__(self, uplink, downlink):
        self.uplink = uplink
        self.downlink = downlink

    @classmethod
    def build(cls, rtt_ms=40.0, up_mbps=10.0, down_mbps=30.0, jitter_ms=0.0,
              loss=0.0, up_trace=None, down_trace=None, seed=0):
        rng = random.Random(seed)
        half = rtt_ms / 2
        return cls(
            Direction(up_mbps, half, jitter_ms, loss, up_trace, rng=random.Random(rng.random())),
            Direction(down_mbps, half, jitter_ms, loss, down_trace, rng=random.Random(rng.random())),
        )
