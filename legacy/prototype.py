import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

HOST = "127.0.0.1"
PORT = 8765
EDGE_MS = 200
LOCAL_MS = 350
OFFER_MS = 1000


def classify_image(runtime_ms):
    sleep(runtime_ms / 1000)
    return {"type": "RESULT", "label": "cat"}


class EdgeHTTPServer(HTTPServer):
    def __init__(self, address, handler):
        self.offers = {}
        super().__init__(address, handler)


class EdgeServer(BaseHTTPRequestHandler):

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        message = json.loads(self.rfile.read(length))

        if self.path == "/request":
            now = monotonic()
            self.server.offers = {
                offer_id: expiry for offer_id, expiry in self.server.offers.items()
                if expiry > now
            }
            offer_id = uuid4().hex
            self.server.offers[offer_id] = now + OFFER_MS / 1000
            self.reply(200, {
                "type": "OFFER",
                "offer_id": offer_id,
                "estimated_ms": EDGE_MS,
                "valid_for_ms": OFFER_MS,
            })
        elif self.path == "/commit":
            expires_at = self.server.offers.pop(message.get("offer_id"), None)
            if expires_at is None or monotonic() >= expires_at:
                self.reply(409, {"type": "REJECT", "reason": "Offer expired or unknown"})
                return

            print("COMMIT accepted. Running the task.", flush=True)
            self.reply(200, classify_image(EDGE_MS))
        else:
            self.reply(404, {"type": "REJECT", "reason": "Unknown endpoint"})

    def reply(self, status, message):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(json.dumps(message).encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


def send(path, message, one_way_delay, cutoff):
    print(f"Mobile -> Edge: {message}")
    request = Request(
        f"http://{HOST}:{PORT}{path}",
        data=json.dumps(message).encode(),
        headers={"Content-Type": "application/json"},
    )
    sleep(one_way_delay)
    timeout = cutoff - monotonic() - one_way_delay
    if timeout <= 0:
        raise TimeoutError("No time left for an Edge response")
    try:
        with urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
    except HTTPError as error:
        with error:
            reply = json.load(error)

    sleep(one_way_delay)
    print(f"Edge -> Mobile: {reply}")
    return reply


def run_mobile(commit_delay, network_rtt_ms, deadline_ms):
    started = monotonic()
    deadline = started + deadline_ms / 1000
    one_way_delay = network_rtt_ms / 2000

    def finish(location, result):
        elapsed_ms = (monotonic() - started) * 1000
        print(f"{location}: {result}")
        print(f"Total: {elapsed_ms:.1f} ms | Deadline: {deadline_ms:g} ms"
              f" | Met: {elapsed_ms <= deadline_ms}")

    def run_local(reason):
        print(f"Decision: LOCAL ({reason})")
        finish("Local", classify_image(LOCAL_MS))

    try:
        # Reserve enough time for local execution if fetching an offer stalls.
        offer = send(
            "/request", {"type": "TASK_REQUEST", "task": "classify_image"},
            one_way_delay, deadline - LOCAL_MS / 1000,
        )
        rtt_ms = (monotonic() - started) * 1000
        if offer.get("type") != "OFFER":
            run_local("Edge did not send an offer")
            return

        edge_remaining_ms = rtt_ms + offer["estimated_ms"]
        time_left_ms = (deadline - monotonic()) * 1000
        print(f"Measured offer RTT: {rtt_ms:.1f} ms"
              f" | Estimated time from commit to result: {edge_remaining_ms:.1f} ms"
              f" | Remaining budget: {time_left_ms:.1f} ms")
        if edge_remaining_ms >= time_left_ms:
            run_local("Edge is unlikely to meet the deadline")
            return
        if rtt_ms >= offer["valid_for_ms"]:
            run_local("Commit is unlikely to reach Edge before the offer expires")
            return

        print("Decision: EDGE")
        # A manual post-decision pause exercises the server's expiry check.
        sleep(commit_delay)
        commit_cutoff = max(deadline, monotonic() + 3) if commit_delay else deadline
        result = send(
            "/commit", {"type": "COMMIT", "offer_id": offer["offer_id"]},
            one_way_delay, commit_cutoff,
        )
        if result.get("type") == "RESULT":
            finish("Edge", result)
        else:
            run_local(result.get("reason", "Edge did not return a result"))
    except (URLError, TimeoutError, ConnectionError) as error:
        run_local(f"Edge unavailable or timed out: {error}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("edge")
    mobile = commands.add_parser("mobile")
    mobile.add_argument("commit_delay", type=float, nargs="?", default=0)
    mobile.add_argument("--network-rtt-ms", type=float, default=0)
    mobile.add_argument("--deadline-ms", type=float, default=800)
    args = parser.parse_args()

    if args.mode == "edge":
        with EdgeHTTPServer((HOST, PORT), EdgeServer) as server:
            print(f"Edge listening at http://{HOST}:{PORT}", flush=True)
            server.serve_forever()
        return

    if not (0 <= args.commit_delay < float("inf")
            and 0 <= args.network_rtt_ms < float("inf")
            and 0 < args.deadline_ms < float("inf")):
        parser.error("Delays must be finite and non-negative, and the deadline must be positive.")
    run_mobile(args.commit_delay, args.network_rtt_ms, args.deadline_ms)


if __name__ == "__main__":
    main()
