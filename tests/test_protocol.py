"""Protocol behaviour tests. Run with:  python3 -m unittest discover -s tests -v"""

import threading
import time
import unittest

from agentnet import protocol as P
from agentnet.link import Direction, Link
from agentnet.mobile import Endpoint, MobileAgent
from agentnet.server import Coordinator, CoordinatorServer


def request(coord, task_id, budget_ms=1000):
    return coord.on_request(P.make("TASK_REQUEST", "m", task_id=task_id,
                                   task="classify_image", budget_ms=budget_ms,
                                   payload_bytes=40_000))


def commit(coord, task_id, offer_id, budget_ms=1000):
    return coord.on_commit(P.make("COMMIT", "m", task_id=task_id, offer_id=offer_id,
                                  budget_ms=budget_ms, payload_bytes=40_000))


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.coord = Coordinator("edge", capacity=1, compute_ms=100, compute_cv=0,
                                 max_queue=1, offer_valid_ms=100)
        self.coord.start()

    def tearDown(self):
        self.coord.stop()

    def test_valid_offer_is_admitted_and_completes(self):
        offer = request(self.coord, "t1")
        self.assertEqual(offer["type"], "OFFER")
        job, reject = commit(self.coord, "t1", offer["offer_id"])
        self.assertIsNone(reject)
        self.assertTrue(job.done.wait(1))
        self.assertEqual(self.coord.result_message(job)["type"], "RESULT")

    def test_expired_offer_is_rejected(self):
        offer = request(self.coord, "t1")
        time.sleep(0.15)
        job, reject = commit(self.coord, "t1", offer["offer_id"])
        self.assertIsNone(job)
        self.assertEqual(reject["reason"], "offer_expired_or_unknown")

    def test_offer_cannot_be_used_twice_or_for_another_task(self):
        offer = request(self.coord, "t1")
        _, reject = commit(self.coord, "t2", offer["offer_id"])
        self.assertEqual(reject["reason"], "offer_expired_or_unknown")

    def test_commit_rechecks_capacity_atomically(self):
        # Both clients get an offer while the edge is idle ...
        a, b = request(self.coord, "a", 250), request(self.coord, "b", 250)
        self.assertEqual((a["type"], b["type"]), ("OFFER", "OFFER"))
        # ... and commit at the same moment. Only work that still fits is admitted.
        results = {}
        barrier = threading.Barrier(2)

        def go(task, offer):
            barrier.wait()
            results[task] = commit(self.coord, task, offer["offer_id"], 150)

        threads = [threading.Thread(target=go, args=x) for x in (("a", a), ("b", b))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        admitted = [t for t, (job, _) in results.items() if job is not None]
        rejected = [r["reason"] for job, r in results.values() if job is None]
        self.assertEqual(len(admitted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertIn(rejected[0], ("capacity_changed", "queue_full"))

    def test_request_rejected_when_deadline_cannot_be_met(self):
        reply = request(self.coord, "t1", budget_ms=50)
        self.assertEqual(reply["type"], "REJECT")
        self.assertEqual(reply["reason"], "cannot_meet_deadline")

    def test_duplicate_commit_returns_same_job(self):
        offer = request(self.coord, "t1")
        job1, _ = commit(self.coord, "t1", offer["offer_id"])
        job2, _ = commit(self.coord, "t1", "whatever")
        self.assertIs(job1, job2)
        self.assertEqual(self.coord.snapshot_stats()["duplicates"], 1)

    def test_cancel_removes_queued_job(self):
        first = self.coord.on_submit(P.make("TASK_SUBMIT", "m", task_id="t1", task="classify_image",
                                            budget_ms=1000, payload_bytes=0))[0]
        time.sleep(0.01)
        second = self.coord.on_submit(P.make("TASK_SUBMIT", "m", task_id="t2", task="classify_image",
                                             budget_ms=1000, payload_bytes=0))[0]
        ack = self.coord.on_cancel(P.make("CANCEL", "m", task_id="t2"))
        self.assertEqual(ack["state"], "cancelled")
        self.assertTrue(first.done.wait(1))
        self.assertEqual(second.state, "cancelled")

    def test_queue_full_rejects_submit(self):
        submit = lambda t: self.coord.on_submit(P.make(
            "TASK_SUBMIT", "m", task_id=t, task="classify_image", budget_ms=1000, payload_bytes=0))
        submit("t1")
        time.sleep(0.01)          # t1 running, queue empty
        submit("t2")              # queued, queue now full
        _, reject = submit("t3")
        self.assertEqual(reject["reason"], "queue_full")


class LinkTests(unittest.TestCase):
    def test_constant_rate_serialization(self):
        d = Direction(rate_mbps=8, delay_ms=10)
        delay, ser = d.send(10_000)            # 80 kbit at 8 Mbit/s = 10 ms
        self.assertAlmostEqual(ser, 0.010, places=3)
        self.assertAlmostEqual(delay, 0.020, places=3)

    def test_trace_replay(self):
        trace = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # 1 packet per ms = 12 Mbit/s
        d = Direction(trace=trace, delay_ms=0)
        _, ser = d.send(15_000)                  # 10 packets -> about 10 ms
        self.assertGreater(ser, 0.008)
        self.assertLess(ser, 0.012)


class PredictionTests(unittest.TestCase):
    def test_compute_scales_with_input_size(self):
        coord = Coordinator("edge", capacity=1, compute_ms=100)
        with coord.lock:
            small = coord.predict_ms(20_000)[0]
            large = coord.predict_ms(80_000)[0]
        self.assertAlmostEqual(small, 50, places=3)
        self.assertAlmostEqual(large, 200, places=3)

    def test_interference_slows_co_running_jobs(self):
        coord = Coordinator("edge", capacity=2, compute_ms=50, compute_cv=0,
                            interference=1.0)
        coord.start()
        try:
            submit = lambda t: coord.on_submit(P.make(
                "TASK_SUBMIT", "m", task_id=t, task="classify_image", budget_ms=1000,
                payload_bytes=40_000))[0]
            a = submit("a")
            time.sleep(0.005)
            b = submit("b")            # starts while "a" runs -> twice as long
            self.assertTrue(b.done.wait(1))
            self.assertGreater(b.compute_s, 0.09)
            self.assertLess(a.compute_s, 0.06)
        finally:
            coord.stop()


class EndToEndTest(unittest.TestCase):
    def test_negotiate_over_http(self):
        server = CoordinatorServer(Coordinator("edge", capacity=1, compute_ms=20))
        server.start_background()
        try:
            agent = MobileAgent("m0", "negotiate", [Endpoint("edge", server.url)],
                                Link.build(rtt_ms=10, jitter_ms=0), deadline_ms=400,
                                payload_bytes=5000, local_ms=300)
            agent.poll_capabilities()
            rec = agent.run_task("m0-t0")
            self.assertEqual(rec["executed_at"], "edge")
            self.assertTrue(rec["met"])
            self.assertGreater(rec["control_bytes"], 0)
        finally:
            server.stop()

    def test_fallback_when_edge_is_down(self):
        agent = MobileAgent("m0", "negotiate", [Endpoint("edge", "http://127.0.0.1:9")],
                            Link.build(rtt_ms=10), deadline_ms=600, local_ms=50)
        rec = agent.run_task("m0-t0")
        self.assertEqual(rec["executed_at"], "local")


if __name__ == "__main__":
    unittest.main()
