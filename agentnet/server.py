"""Edge / cloud coordinator agent.

A coordinator owns a fixed number of workers (its capacity) and a bounded
queue. It answers TASK_REQUEST with a time-limited OFFER or a REJECT, and
admits work only through an atomic COMMIT: the offer must still be valid,
the queue must have room, and the completion time predicted *at commit
time* must still fit the client's budget. Admitted work is reserved in the
queue, so two clients can never both believe they got the same free slot.

TASK_SUBMIT is the "direct submission" baseline: the job is queued without
any negotiation, as long as the queue is not full.
"""

import heapq
import math
import random
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import protocol as P

SUPPORTED_TASKS = ("classify_image",)


def now():
    return time.monotonic()


class Job:
    def __init__(self, task_id, client, size, nominal_s, via):
        self.task_id = task_id
        self.client = client
        self.size = size                  # input bytes
        self.nominal_s = nominal_s        # expected compute time without interference
        self.compute_s = None             # actual, drawn when the job starts
        self.via = via                    # "commit" or "submit"
        self.state = "queued"
        self.enqueued_at = now()
        self.started_at = None
        self.finished_at = None
        self.cancelled = False
        self.result = None
        self.features = None
        self.predictions = None
        self.done = threading.Event()


class Coordinator:
    """Edge or cloud agent.

    Service model: a job's compute time is proportional to its input size
    (compute_ms is the mean for a P.REF_PAYLOAD_BYTES image), with lognormal
    noise. With `interference` > 0, jobs that share the machine slow each
    other down (e.g. two inferences sharing one GPU): a job that starts while
    k other jobs run takes (1 + interference * k) times longer. The analytic
    estimator does not model interference; the optional ML predictor learns
    it from measurements.
    """

    def __init__(self, name, capacity=2, compute_ms=100.0, compute_cv=0.2,
                 max_queue=10, offer_valid_ms=300.0, seed=0, predictor=None,
                 interference=0.0):
        self.name = name
        self.capacity = capacity
        self.compute_ms = compute_ms
        self.compute_cv = compute_cv
        self.max_queue = max_queue
        self.offer_valid_ms = offer_valid_ms
        self.interference = interference
        self.predictor = predictor        # optional ML model, see predictor.py
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.work = threading.Condition(self.lock)
        self.queue = deque()
        self.running = {}
        self.offers = {}                  # offer_id -> (expires_at, task_id)
        self.jobs = {}                    # task_id -> Job
        self.stats = Counter()
        self.max_queue_seen = 0
        self.samples = []                 # per-job features, predictions, actual
        self._stopping = False
        self._workers = [threading.Thread(target=self._worker, daemon=True)
                         for _ in range(capacity)]

    # ----- lifecycle -------------------------------------------------------
    def start(self):
        for worker in self._workers:
            worker.start()

    def stop(self):
        with self.work:
            self._stopping = True
            self.work.notify_all()

    def nominal_ms(self, size):
        return self.compute_ms * max(size, 1) / P.REF_PAYLOAD_BYTES

    def _draw_compute_s(self, job):
        base = job.nominal_s
        if self.compute_cv > 0:
            sigma = math.sqrt(math.log(1 + self.compute_cv ** 2))
            base *= self.rng.lognormvariate(-sigma ** 2 / 2, sigma)
        others = len(self.running) - 1               # job itself is already running
        return base * (1 + self.interference * max(0, others))

    def _worker(self):
        while True:
            with self.work:
                while not self.queue and not self._stopping:
                    self.work.wait()
                if self._stopping:
                    return
                job = self.queue.popleft()
                job.state = "running"
                job.started_at = now()
                self.running[job.task_id] = job
                job.compute_s = self._draw_compute_s(job)
            time.sleep(job.compute_s)  # stand-in for running the classifier
            with self.lock:
                job.finished_at = now()
                del self.running[job.task_id]
                if job.cancelled:
                    job.state = "late"
                    self.stats["late_results"] += 1
                else:
                    job.state = "done"
                    self.stats["completed"] += 1
                queue_ms = (job.started_at - job.enqueued_at) * 1000
                compute_ms = (job.finished_at - job.started_at) * 1000
                job.result = {"label": "cat", "queue_ms": round(queue_ms, 2),
                              "compute_ms": round(compute_ms, 2)}
                self.samples.append({**job.features, **job.predictions,
                                     "actual_ms": round(queue_ms + compute_ms, 2),
                                     "via": job.via})
            job.done.set()

    # ----- prediction ------------------------------------------------------
    def features(self, size):
        """What the coordinator knows when a job of `size` bytes arrives.
        Caller holds the lock."""
        t = now()
        remaining = [max(0.0, j.nominal_s - (t - j.started_at)) * 1000
                     for j in self.running.values()]
        queued = [j.nominal_s * 1000 for j in self.queue]
        return {
            "queue_len": len(self.queue),
            "running": len(self.running),
            "capacity": self.capacity,
            "queued_work_ms": round(sum(queued), 2),
            "running_remaining_ms": round(sum(remaining), 2),
            "own_compute_ms": round(self.nominal_ms(size), 2),
        }, remaining, queued

    def analytic_ms(self, size):
        """List-schedule queued work onto the workers (nominal service times,
        no interference) and add the job's own nominal compute time."""
        features, remaining, queued = self.features(size)
        if len(remaining) + len(queued) < self.capacity:
            wait = 0.0
        else:
            free = remaining + [0.0] * (self.capacity - len(remaining))
            heapq.heapify(free)
            for work in queued:
                heapq.heappush(free, heapq.heappop(free) + work)
            wait = free[0]
        features["analytic_ms"] = round(wait + features["own_compute_ms"], 2)
        return features

    def predict_ms(self, size):
        """Predicted time from admission to result (queueing + compute)."""
        features = self.analytic_ms(size)
        predictions = {"analytic_ms": features["analytic_ms"], "ml_ms": ""}
        used = features["analytic_ms"]
        if self.predictor is not None:
            used = max(features["own_compute_ms"], self.predictor.predict(features))
            predictions["ml_ms"] = round(used, 2)
        return used, features, predictions

    def _enqueue(self, task_id, client, size, via):
        job = Job(task_id, client, size, self.nominal_ms(size) / 1000, via)
        _, features, predictions = self.predict_ms(size)
        job.features = features
        job.predictions = predictions
        self.jobs[task_id] = job
        self.queue.append(job)
        self.max_queue_seen = max(self.max_queue_seen, len(self.queue))
        self.work.notify()
        return job

    def _purge_offers(self):
        t = now()
        expired = [oid for oid, (exp, _) in self.offers.items() if exp <= t]
        for oid in expired:
            del self.offers[oid]
        self.stats["offers_expired_unused"] += len(expired)

    # ----- protocol handlers ----------------------------------------------
    def capability(self):
        with self.lock:
            return P.make(
                "CAPABILITY", self.name,
                tasks=list(SUPPORTED_TASKS),
                capacity=self.capacity,
                running=len(self.running),
                queue_len=len(self.queue),
                max_queue=self.max_queue,
                est_wait_ms=round(self.predict_ms(P.REF_PAYLOAD_BYTES)[0]
                                  - self.compute_ms, 2),
                compute_ms=self.compute_ms,
                offer_valid_ms=self.offer_valid_ms,
            )

    def on_request(self, msg):
        task_id = msg["task_id"]
        with self.lock:
            self.stats["requests"] += 1
            self._purge_offers()
            if msg.get("task") not in SUPPORTED_TASKS:
                self.stats["reject_unsupported"] += 1
                return P.make("REJECT", self.name, task_id=task_id, reason="unsupported_task")
            if len(self.queue) >= self.max_queue:
                self.stats["reject_queue_full"] += 1
                return P.make("REJECT", self.name, task_id=task_id, reason="queue_full")
            predicted = self.predict_ms(msg.get("payload_bytes", P.REF_PAYLOAD_BYTES))[0]
            if predicted > msg["budget_ms"]:
                self.stats["reject_deadline"] += 1
                return P.make("REJECT", self.name, task_id=task_id,
                              reason="cannot_meet_deadline", predicted_ms=round(predicted, 2))
            offer_id = P.new_id()
            self.offers[offer_id] = (now() + self.offer_valid_ms / 1000, task_id)
            self.stats["offers"] += 1
            return P.make("OFFER", self.name, task_id=task_id, offer_id=offer_id,
                          predicted_ms=round(predicted, 2),
                          valid_for_ms=self.offer_valid_ms,
                          queue_len=len(self.queue))

    def on_commit(self, msg):
        """Atomic validate-and-reserve. Returns (job, None) or (None, REJECT)."""
        task_id = msg["task_id"]
        with self.lock:
            self.stats["commits"] += 1
            if task_id in self.jobs:                      # duplicate suppression
                self.stats["duplicates"] += 1
                return self.jobs[task_id], None
            entry = self.offers.pop(msg.get("offer_id"), None)
            if entry is None or entry[0] <= now() or entry[1] != task_id:
                self.stats["reject_offer_expired"] += 1
                return None, P.make("REJECT", self.name, task_id=task_id,
                                    reason="offer_expired_or_unknown")
            if len(self.queue) >= self.max_queue:
                self.stats["reject_commit_queue_full"] += 1
                return None, P.make("REJECT", self.name, task_id=task_id, reason="queue_full")
            predicted = self.predict_ms(msg.get("payload_bytes", P.REF_PAYLOAD_BYTES))[0]
            if predicted > msg["budget_ms"]:
                self.stats["reject_commit_deadline"] += 1
                return None, P.make("REJECT", self.name, task_id=task_id,
                                    reason="capacity_changed", predicted_ms=round(predicted, 2))
            self.stats["admitted"] += 1
            return self._enqueue(task_id, msg["sender"],
                                 msg.get("payload_bytes", P.REF_PAYLOAD_BYTES), "commit"), None

    def on_submit(self, msg):
        task_id = msg["task_id"]
        with self.lock:
            self.stats["submits"] += 1
            if task_id in self.jobs:
                self.stats["duplicates"] += 1
                return self.jobs[task_id], None
            if len(self.queue) >= self.max_queue:
                self.stats["reject_submit_queue_full"] += 1
                return None, P.make("REJECT", self.name, task_id=task_id, reason="queue_full")
            self.stats["admitted"] += 1
            return self._enqueue(task_id, msg["sender"],
                                 msg.get("payload_bytes", P.REF_PAYLOAD_BYTES), "submit"), None

    def on_cancel(self, msg):
        task_id = msg["task_id"]
        with self.lock:
            self.stats["cancels"] += 1
            job = self.jobs.get(task_id)
            if job is None:
                return P.make("ACK", self.name, task_id=task_id, state="unknown")
            if job.state == "queued":
                self.queue.remove(job)
                job.state = "cancelled"
                job.cancelled = True
                self.stats["cancelled_before_start"] += 1
                job.done.set()
            elif job.state == "running":
                job.cancelled = True              # result will be counted as late
            return P.make("ACK", self.name, task_id=task_id, state=job.state)

    def on_status(self, task_id):
        with self.lock:
            job = self.jobs.get(task_id)
            if job is None:
                return P.make("STATUS", self.name, task_id=task_id, state="unknown")
            fields = {"state": job.state}
            if job.state == "queued":
                fields["position"] = list(self.queue).index(job)
            return P.make("STATUS", self.name, task_id=task_id, **fields)

    def result_message(self, job):
        return P.make("RESULT", self.name, task_id=job.task_id, **job.result)

    def snapshot_stats(self):
        with self.lock:
            stats = dict(self.stats)
            stats["max_queue_seen"] = self.max_queue_seen
            return stats


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, msg):
        body = P.encode(msg)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client gave up (timeout) before the reply

    def do_GET(self):
        coord = self.server.coordinator
        url = urlparse(self.path)
        if url.path == "/capability":
            self._send(200, coord.capability())
        elif url.path == "/status":
            task_id = parse_qs(url.query).get("task_id", [""])[0]
            self._send(200, coord.on_status(task_id))
        else:
            self._send(404, P.make("REJECT", coord.name, task_id=None, reason="unknown_endpoint"))

    def do_POST(self):
        coord = self.server.coordinator
        received = now()
        try:
            length = int(self.headers.get("Content-Length", 0))
            msg = P.decode(self.rfile.read(length))
        except (ValueError, KeyError):
            self._send(400, P.make("REJECT", coord.name, task_id=None, reason="bad_message"))
            return

        kind = msg["type"]
        if kind == "TASK_REQUEST":
            reply = coord.on_request(msg)
            reply["server_ms"] = round((now() - received) * 1000, 2)
            self._send(200, reply)
            return
        if kind == "CANCEL":
            self._send(200, coord.on_cancel(msg))
            return
        if kind not in ("COMMIT", "TASK_SUBMIT"):
            self._send(400, P.make("REJECT", coord.name, task_id=msg.get("task_id"),
                                   reason="unexpected_type"))
            return

        handler = coord.on_commit if kind == "COMMIT" else coord.on_submit
        job, reject = handler(msg)
        if reject is not None:
            reject["server_ms"] = round((now() - received) * 1000, 2)
            self._send(409, reject)
            return
        # Long-poll: hold the HTTP exchange open until the job finishes. The
        # client applies its own deadline-based timeout and sends CANCEL.
        job.done.wait(timeout=max(1.0, msg.get("budget_ms", 0) / 1000 + 5))
        if job.state in ("done", "late") and job.result is not None:
            reply = coord.result_message(job)
        else:
            reply = coord.on_status(job.task_id)
        reply["server_ms"] = round((now() - received) * 1000, 2)
        self._send(200, reply)


class CoordinatorServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, coordinator, host="127.0.0.1", port=0):
        self.coordinator = coordinator
        super().__init__((host, port), _Handler)

    @property
    def url(self):
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def start_background(self):
        self.coordinator.start()
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread

    def stop(self):
        self.shutdown()
        self.server_close()
        self.coordinator.stop()
