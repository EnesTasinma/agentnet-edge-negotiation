"""Message format of the agent coordination protocol.

Every message is a small JSON object carried in the body of an HTTP request
or response. The common header fields are:

    v        protocol version
    type     message type (see TYPES)
    msg_id   unique id of this message
    sender   id of the agent that produced it
    ts_ms    sender's wall-clock timestamp in milliseconds

Message types and their extra fields:

    CAPABILITY    tasks, capacity, running, queue_len, max_queue,
                  est_wait_ms, compute_ms, offer_valid_ms
    TASK_REQUEST  task_id, task, budget_ms, payload_bytes
    OFFER         task_id, offer_id, predicted_ms, valid_for_ms, queue_len
    REJECT        task_id, reason, [predicted_ms]
    COMMIT        task_id, offer_id, budget_ms, payload_bytes
    TASK_SUBMIT   task_id, task, budget_ms, payload_bytes   (direct baseline)
    RESULT        task_id, label, queue_ms, compute_ms, server_ms
    STATUS        task_id, state, [position], [eta_ms]
    CANCEL        task_id
    ACK           task_id, state

budget_ms is always the time the server has left to finish the task, i.e.
the mobile agent's remaining deadline minus its own estimate of the network
time still needed (upload of the input and download of the result). Sending
a relative budget avoids depending on synchronized clocks.
"""

import json
import time
import uuid

VERSION = 1

TYPES = (
    "CAPABILITY", "TASK_REQUEST", "OFFER", "REJECT", "COMMIT",
    "TASK_SUBMIT", "RESULT", "STATUS", "CANCEL", "ACK",
)

# Approximate size of an HTTP/1.1 request line or status line plus headers.
# It is added to every message so that "control bytes" reflect what the
# network actually carries, not only the JSON body.
HTTP_OVERHEAD_BYTES = 180

# Input size for which a coordinator's advertised compute_ms holds. Compute
# time scales linearly with the input size (larger images take longer).
REF_PAYLOAD_BYTES = 40_000


def new_id():
    return uuid.uuid4().hex[:16]


def make(msg_type, sender, **fields):
    if msg_type not in TYPES:
        raise ValueError(f"unknown message type {msg_type}")
    msg = {
        "v": VERSION,
        "type": msg_type,
        "msg_id": new_id(),
        "sender": sender,
        "ts_ms": round(time.time() * 1000),
    }
    msg.update(fields)
    return msg


def encode(msg):
    return json.dumps(msg, separators=(",", ":")).encode()


def decode(data):
    msg = json.loads(data)
    if not isinstance(msg, dict) or msg.get("type") not in TYPES:
        raise ValueError("not a protocol message")
    return msg


def wire_bytes(body_len):
    """Bytes on the wire for one message whose JSON body has body_len bytes."""
    return body_len + HTTP_OVERHEAD_BYTES


def short(msg):
    """Compact one-line rendering used by the verbose demo output."""
    skip = {"v", "msg_id", "sender", "ts_ms"}
    fields = ", ".join(f"{k}={v}" for k, v in msg.items() if k not in skip and k != "type")
    return f"{msg['type']}({fields})"
