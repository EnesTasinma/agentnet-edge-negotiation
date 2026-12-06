"""Mobile agent: owns tasks with deadlines and decides where each one runs.

Internal modules (not separate agents, as in the proposal):
  monitor  - measures RTT per endpoint and the uplink rate, polls CAPABILITY
  predict  - estimates completion time of each option (local, edge, cloud)
  execute  - runs the chosen option, handles REJECT / timeout / fallback

Placement policies:
  local      always run on the device
  edge       always submit directly to the edge (TASK_SUBMIT)
  cloud      always submit directly to the cloud (TASK_SUBMIT)
  heuristic  queue-aware direct submission: pick the option with the lowest
             predicted completion using the last CAPABILITY advertisement,
             then submit directly (no negotiation)
  negotiate  same placement rule, but the queue information comes from fresh
             OFFERs, and remote work is admitted only through an atomic COMMIT

`heuristic` vs `negotiate` is the main comparison of the project: same
placement policy, with and without the negotiation protocol.
"""

import math
import random
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import protocol as P

POLICIES = ("local", "edge", "cloud", "heuristic", "negotiate")
TASK = "classify_image"


def now():
    return time.monotonic()


class Ewma:
    def __init__(self, alpha=0.3, value=None):
        self.alpha = alpha
        self.value = value
        self.lock = threading.Lock()

    def update(self, sample):
        with self.lock:
            if self.value is None:
                self.value = sample
            else:
                self.value += self.alpha * (sample - self.value)


class Endpoint:
    def __init__(self, name, url, backhaul_ms=0.0):
        self.name = name
        self.url = url.rstrip("/")
        self.backhaul_s = backhaul_ms / 1000
        self.cap = None
        self.cap_at = None
        self.rtt_ms = Ewma()


class TaskTrace:
    """Per-task byte and message accounting."""

    def __init__(self, size=0):
        self.size = size       # input bytes of the task
        self.control_bytes = 0
        self.payload_bytes = 0
        self.messages = 0
        self.helpers = []      # background exchanges whose bytes still count
        self.lock = threading.Lock()

    def add(self, control, payload, messages):
        with self.lock:
            self.control_bytes += control
            self.payload_bytes += payload
            self.messages += messages


class MobileAgent:
    def __init__(self, agent_id, policy, endpoints, link, deadline_ms=500.0,
                 payload_bytes=40_000, local_ms=250.0, local_cv=0.15,
                 cap_interval_ms=500.0, seed=0, verbose=False, payload_cv=0.0,
                 adaptive=False):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        self.id = agent_id
        self.policy = policy
        self.endpoints = list(endpoints)
        self.by_name = {ep.name: ep for ep in self.endpoints}
        self.link = link
        self.deadline_ms = deadline_ms
        self.payload_bytes = payload_bytes
        self.local_ms = local_ms
        self.local_cv = local_cv
        self.cap_interval_s = cap_interval_ms / 1000
        self.rng = random.Random(seed)
        self.verbose = verbose
        self.local_lock = threading.Lock()      # one local worker per device
        self.pending_lock = threading.Lock()
        self.local_pending_ms = 0.0
        self.payload_cv = payload_cv
        self.adaptive = adaptive
        self.base_interval_s = cap_interval_ms / 1000
        self.up_rate_bps = Ewma(value=link.uplink.mean_rate_bps())
        self.nominal_rtt_ms = (link.uplink.delay_s + link.downlink.delay_s) * 1000
        self.overhead = TaskTrace()             # CAPABILITY polls, CANCELs
        self.records = []
        self._stop = threading.Event()

    # ----- logging ---------------------------------------------------------
    def log(self, text):
        if self.verbose:
            print(f"[{self.id}] {text}", flush=True)

    # ----- transport -------------------------------------------------------
    def exchange(self, ep, method, path, msg, trace, payload=0, timeout=None):
        """One request/response over the emulated link. Raises TimeoutError
        or OSError (unreachable) on failure."""
        body = P.encode(msg) if msg is not None else b""
        up_wire = P.wire_bytes(len(body)) + payload
        t0 = now()
        up_delay, serialization = self.link.uplink.send(up_wire)
        if payload and serialization > 0:
            self.up_rate_bps.update(up_wire * 8 / serialization)
        if msg is not None:
            self.log(f"-> {ep.name}: {P.short(msg)}")
        wait = up_delay + ep.backhaul_s
        if timeout is not None and wait >= timeout:
            time.sleep(max(0.0, timeout))
            trace.add(P.wire_bytes(len(body)), payload, 1)
            raise TimeoutError("uplink slower than the remaining time")
        time.sleep(wait)

        http_timeout = None if timeout is None else timeout - (now() - t0)
        if http_timeout is not None and http_timeout <= 0:
            trace.add(P.wire_bytes(len(body)), payload, 1)
            raise TimeoutError("no time left")
        request = Request(ep.url + path, data=body if method == "POST" else None,
                          method=method, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=http_timeout) as response:
                data = response.read()
        except HTTPError as error:
            with error:
                data = error.read()
        except (socket.timeout, TimeoutError) as error:
            trace.add(P.wire_bytes(len(body)), payload, 1)
            raise TimeoutError("response timed out") from error
        except URLError as error:
            trace.add(P.wire_bytes(len(body)), payload, 1)
            if isinstance(error.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError("response timed out") from error
            raise OSError(f"{ep.name} unreachable: {error.reason}") from error

        reply = P.decode(data)
        down_wire = P.wire_bytes(len(data))
        down_delay, _ = self.link.downlink.send(down_wire)
        time.sleep(down_delay + ep.backhaul_s)
        trace.add(P.wire_bytes(len(body)) + down_wire, payload, 2)
        if payload == 0:
            ep.rtt_ms.update((now() - t0) * 1000 - reply.get("server_ms", 0))
        if msg is not None:
            self.log(f"<- {ep.name}: {P.short(reply)}")
        return reply

    # ----- monitor ---------------------------------------------------------
    def poll_capabilities(self):
        for ep in self.endpoints:
            try:
                cap = self.exchange(ep, "GET", "/capability", None, self.overhead,
                                    timeout=2.0)
            except OSError:
                continue
            ep.cap, ep.cap_at = cap, now()

    def _poller(self):
        while not self._stop.wait(self.cap_interval_s * self.rng.uniform(0.8, 1.2)):
            before = {ep.name: ep.cap for ep in self.endpoints}
            self.poll_capabilities()
            if self.adaptive:
                self._adapt_interval(before)

    def _adapt_interval(self, before):
        """Adaptive advertisement interval (information age vs. cost).

        Poll faster while the advertised queues are changing, slower while
        they are stable, and slower on a slow or high-latency access link,
        where every poll costs more airtime and arrives older anyway."""
        changed = False
        for ep in self.endpoints:
            old, new = before.get(ep.name), ep.cap
            if old and new and (abs(new["queue_len"] - old["queue_len"]) >= 2
                                or abs(new["est_wait_ms"] - old["est_wait_ms"]) > 50):
                changed = True
        interval = self.cap_interval_s * (0.5 if changed else 1.5)
        worst_rtt = max(self.rtt_ms(ep) for ep in self.endpoints)
        if worst_rtt > 150 or self.up_rate_bps.value < 2e6:
            interval *= 1.5
        self.cap_interval_s = min(4 * self.base_interval_s,
                                  max(self.base_interval_s / 4, interval))

    # ----- predict ---------------------------------------------------------
    def rtt_ms(self, ep):
        if ep.rtt_ms.value is not None:
            return ep.rtt_ms.value
        return self.nominal_rtt_ms + 2000 * ep.backhaul_s

    def upload_ms(self, size):
        return size * 8 / self.up_rate_bps.value * 1000

    def network_ms(self, ep, size):
        return self.rtt_ms(ep) + self.upload_ms(size)

    def local_compute_ms(self, size):
        return self.local_ms * size / P.REF_PAYLOAD_BYTES

    def local_estimate_ms(self, size):
        with self.pending_lock:
            return self.local_pending_ms + self.local_compute_ms(size)

    def server_budget_ms(self, ep, deadline, size):
        return round((deadline - now()) * 1000 - self.network_ms(ep, size), 1)

    # ----- execute ---------------------------------------------------------
    def run_local(self, size):
        nominal = self.local_compute_ms(size)
        with self.pending_lock:
            self.local_pending_ms += nominal
        try:
            with self.local_lock:
                sigma = math.sqrt(math.log(1 + self.local_cv ** 2))
                mu = math.log(nominal) - sigma ** 2 / 2
                time.sleep(self.rng.lognormvariate(mu, sigma) / 1000)
        finally:
            with self.pending_lock:
                self.local_pending_ms -= nominal
        return "local"

    def cancel_async(self, ep, task_id):
        msg = P.make("CANCEL", self.id, task_id=task_id)

        def send():
            try:
                self.exchange(ep, "POST", "/cancel", msg, self.overhead, timeout=2.0)
            except OSError:
                pass

        threading.Thread(target=send, daemon=True).start()

    def remote(self, ep, msg, path, deadline, trace):
        """Send a payload-carrying COMMIT or TASK_SUBMIT. Returns (ok, reason)."""
        timeout = deadline - now()
        if timeout <= 0:
            return False, "deadline_passed"
        try:
            reply = self.exchange(ep, "POST", path, msg, trace,
                                  payload=trace.size, timeout=timeout)
        except TimeoutError:
            self.cancel_async(ep, msg["task_id"])
            return False, "timeout"
        except OSError:
            return False, "unreachable"
        if reply["type"] == "RESULT":
            return True, ""
        return False, reply.get("reason", reply["type"].lower())

    def direct(self, ep, task_id, deadline, trace):
        msg = P.make("TASK_SUBMIT", self.id, task_id=task_id, task=TASK,
                     budget_ms=self.server_budget_ms(ep, deadline, trace.size),
                     payload_bytes=trace.size)
        ok, reason = self.remote(ep, msg, "/submit", deadline, trace)
        if ok:
            return ep.name, False, ""
        self.log(f"fallback to local ({reason})")
        return self.run_local(trace.size), True, reason

    def heuristic(self, task_id, deadline, trace, rec):
        size = trace.size
        best, best_ms = None, self.local_estimate_ms(size)
        for ep in self.endpoints:
            cap = ep.cap
            if cap is None or cap["queue_len"] >= cap["max_queue"]:
                continue
            estimate = (self.network_ms(ep, size) + cap["est_wait_ms"]
                        + cap["compute_ms"] * size / P.REF_PAYLOAD_BYTES)
            if estimate < best_ms:
                best, best_ms = ep, estimate
        rec["predicted_ms"] = round(best_ms, 1)
        if best is None:
            return self.run_local(size), False, ""
        rec["info_age_ms"] = round((now() - best.cap_at) * 1000, 1)
        return self.direct(best, task_id, deadline, trace)

    def _ask(self, ep, task_id, deadline, trace, timeout, out, cond):
        msg = P.make("TASK_REQUEST", self.id, task_id=task_id, task=TASK,
                     budget_ms=self.server_budget_ms(ep, deadline, trace.size),
                     payload_bytes=trace.size)
        try:
            reply = self.exchange(ep, "POST", "/request", msg, trace, timeout=timeout)
            result = (reply, now())
        except OSError:
            result = None
        with cond:
            out[ep.name] = result
            cond.notify()

    def _best_remote_ms(self, replies, size):
        best = math.inf
        for name, got in list(replies.items()):
            if got and got[0]["type"] == "OFFER":
                best = min(best, self.network_ms(self.by_name[name], size)
                           + got[0]["predicted_ms"])
        return best

    def _lower_bound_ms(self, ep, asked_at, size):
        """Earliest possible completion via an endpoint that has not answered yet."""
        reply_in = max(0.0, self.rtt_ms(ep) - (now() - asked_at) * 1000)
        compute = ep.cap["compute_ms"] * size / P.REF_PAYLOAD_BYTES if ep.cap else 0.0
        return reply_in + self.network_ms(ep, size) + compute

    def negotiate(self, task_id, deadline, trace, rec):
        size = trace.size
        local_ms = self.local_estimate_ms(size)
        remaining_ms = (deadline - now()) * 1000
        candidates = [ep for ep in self.endpoints
                      if not (ep.cap and ep.cap["queue_len"] >= ep.cap["max_queue"]
                              and now() - ep.cap_at < self.cap_interval_s)]
        # Keep enough time to fall back to local execution if nobody answers.
        # If local execution cannot meet the deadline anyway, there is nothing
        # to protect, so wait for offers until the deadline.
        slowest_rtt = max((self.rtt_ms(ep) for ep in candidates), default=0.0)
        ask_timeout_ms = remaining_ms - local_ms
        if ask_timeout_ms < 1.5 * slowest_rtt:
            ask_timeout_ms = remaining_ms
        ask_timeout = ask_timeout_ms / 1000
        if not candidates or ask_timeout <= 0:
            rec["predicted_ms"] = round(local_ms, 1)
            return self.run_local(size), False, ""

        # Ask all candidates in parallel.
        replies, cond = {}, threading.Condition()
        asked_at = now()
        for ep in candidates:
            asker = threading.Thread(target=self._ask, daemon=True,
                                     args=(ep, task_id, deadline, trace, ask_timeout, replies, cond))
            asker.start()
            trace.helpers.append(asker)

        tried, tried_remote, reason = set(), False, ""
        while True:
            with cond:
                # Decide as soon as the best option in hand cannot be beaten by
                # any endpoint that has not answered yet.
                while True:
                    pending = [ep for ep in candidates
                               if ep.name not in replies and ep.name not in tried]
                    best = min(self._best_remote_ms(
                        {n: g for n, g in replies.items() if n not in tried}, size),
                        self.local_estimate_ms(size))
                    if not pending or now() >= deadline:
                        break
                    if any(n not in tried for n in replies) and \
                            best <= min(self._lower_bound_ms(ep, asked_at, size) for ep in pending):
                        break
                    cond.wait(timeout=0.005)
                snapshot = {n: g for n, g in replies.items() if n not in tried and g}

            options = [(self.local_estimate_ms(size), None, None)]
            for name, (reply, received_at) in snapshot.items():
                if reply["type"] == "OFFER":
                    ep = self.by_name[name]
                    options.append((self.network_ms(ep, size) + reply["predicted_ms"], ep,
                                    (reply, received_at)))
            options.sort(key=lambda option: option[0])
            if rec["offers"] is None:
                rec["offers"] = len(options) - 1
                rec["predicted_ms"] = round(options[0][0], 1)
            _, ep, offer = options[0]
            if ep is None:
                break
            tried.add(ep.name)
            reply, received_at = offer
            # Skip offers that will have expired by the time COMMIT arrives.
            arrival = now() + (self.rtt_ms(ep) / 2 + self.upload_ms(size)) / 1000
            if arrival > received_at + reply["valid_for_ms"] / 1000:
                reason = "offer_would_expire"
                continue
            tried_remote = True
            msg = P.make("COMMIT", self.id, task_id=task_id, offer_id=reply["offer_id"],
                         budget_ms=self.server_budget_ms(ep, deadline, size),
                         payload_bytes=size)
            ok, reason = self.remote(ep, msg, "/commit", deadline, trace)
            if ok:
                return ep.name, False, ""
            if reason in ("timeout", "deadline_passed"):
                break
            # REJECT at commit time: try the next offer (possibly one that is
            # still on its way), otherwise fall back to local execution.
        if tried_remote:
            self.log(f"fallback to local ({reason})")
        return self.run_local(size), tried_remote, reason

    # ----- task lifecycle --------------------------------------------------
    def draw_size(self):
        if self.payload_cv <= 0:
            return self.payload_bytes
        sigma = math.sqrt(math.log(1 + self.payload_cv ** 2))
        return max(2000, int(self.payload_bytes * self.rng.lognormvariate(-sigma ** 2 / 2, sigma)))

    def run_task(self, task_id, size=None):
        started = now()
        deadline = started + self.deadline_ms / 1000
        trace = TaskTrace(size or self.draw_size())
        rec = {"agent": self.id, "task_id": task_id, "policy": self.policy,
               "deadline_ms": self.deadline_ms, "predicted_ms": None,
               "info_age_ms": None, "offers": None}
        if self.policy == "local":
            where, fallback, reason = self.run_local(trace.size), False, ""
        elif self.policy in ("edge", "cloud"):
            where, fallback, reason = self.direct(self.by_name[self.policy], task_id,
                                                  deadline, trace)
        elif self.policy == "heuristic":
            where, fallback, reason = self.heuristic(task_id, deadline, trace, rec)
        else:
            where, fallback, reason = self.negotiate(task_id, deadline, trace, rec)
        latency_ms = (now() - started) * 1000
        for helper in trace.helpers:
            helper.join(timeout=2.0)
        rec.update({
            "executed_at": where,
            "fallback": fallback,
            "reason": reason,
            "latency_ms": round(latency_ms, 2),
            "met": latency_ms <= self.deadline_ms,
            "control_bytes": trace.control_bytes,
            "payload_bytes": trace.payload_bytes,
            "input_bytes": trace.size,
            "messages": trace.messages,
        })
        self.log(f"{task_id}: {where} in {latency_ms:.1f} ms "
                 f"({'met' if rec['met'] else 'MISSED'} {self.deadline_ms:g} ms deadline)")
        self.records.append(rec)
        return rec

    def run(self, n_tasks, interval_ms, arrival="poisson", burst_size=4, start_at=None):
        """Generate n_tasks tasks and run them concurrently as they arrive."""
        if self.policy in ("heuristic", "negotiate"):
            self.poll_capabilities()
            poller = threading.Thread(target=self._poller, daemon=True)
            poller.start()
        if start_at is not None:
            time.sleep(max(0.0, start_at - now()))
        workers = []
        mean_s = interval_ms / 1000
        for i in range(n_tasks):
            if arrival == "bursty":
                # Tasks come in back-to-back bursts; the mean rate is unchanged.
                gap = self.rng.expovariate(1 / (mean_s * burst_size)) if i % burst_size == 0 else 0.002
            else:
                gap = self.rng.expovariate(1 / mean_s)
            time.sleep(gap)
            t = threading.Thread(target=self.run_task, args=(f"{self.id}-t{i}",), daemon=True)
            t.start()
            workers.append(t)
        for t in workers:
            t.join()
        self._stop.set()
        return self.records
