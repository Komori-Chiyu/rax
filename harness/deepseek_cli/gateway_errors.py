"""Read-only attribution of gateway responses to individual native DSH provider requests."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from harness.deepseek_cli.fair_idle import ENDPOINT, MODEL, entries, native_transport, watchdog_ms


CONTENT = {f"{side} {modality}data may contain inappropriate content."
           for side in ("Input", "Output") for modality in ("", "text ", "image ")}
RETRYABLE = {"HTTP_502", "HTTP_503", "HTTP_504"}
UUID = re.compile(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")
TIMEOUTS = {"UND_ERR_HEADERS_TIMEOUT", "UND_ERR_CONNECT_TIMEOUT", "UND_ERR_BODY_TIMEOUT", "ETIMEDOUT"}
EVENTS = ("session", "step/start", "assistant/attempt", "assistant/message", "compaction/start",
          "compaction/end", "turn/start", "turn/end")


def rows(path, prefix=None):
    if path.is_file() and path.resolve() == path:
        yield from entries(path, prefix)


def milliseconds(value):
    return round(value * 1000) if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def classify(failure, status=None, *, summary=False):
    message = failure.get("message")
    if not isinstance(message, str):
        return None
    if watchdog_ms(failure):
        return "STREAM_IDLE_TIMEOUT"
    for timeout in TIMEOUTS:
        if re.search(r"\b" + timeout + r"\b", message) and (summary or failure.get("code") in {"TIMEOUT", "TRANSPORT"}):
            return timeout
    detail = message
    code = re.match(r"^400\s*:\s*", message)
    if code:
        try:
            obj = json.loads(message[code.end():])
        except ValueError:
            obj = None
        if isinstance(obj, dict) and obj.get("type") == "invalid_request_error" and isinstance(obj.get("message"), str):
            detail = obj["message"]
            status = 400 if status is None else status
    if status == 400 and any(detail == phrase or "[" + phrase + "]" in detail for phrase in CONTENT):
        return "HTTP_400_CONTENT"
    transport = native_transport(failure if not summary else {**failure, "code": "SERVER"})
    if transport in RETRYABLE:
        return transport
    return None


def explicit_noncontent_400(failure):
    """A generic 'Bad Request' or unknown provider failure cannot resolve a wire 400."""
    message = failure.get("message")
    return isinstance(message, str) and bool(re.search(
        r"\b(?:invalid (?:schema|parameter|field|value)|unknown (?:field|parameter)|"
        r"unsupported (?:parameter|field)|context[_ ]length[_ ]exceeded|maximum context length)\b",
        message, re.I))


def scan(home: Path, sid: str):
    """Return sanitized evidence. This function never writes, retries or changes a run."""
    empty = dict(requests=[], content_receipts=[], uncounted_timeouts=[], unresolved_400=0)
    try:
        return _scan(home, sid, empty.copy())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        # A partial/corrupt log cannot justify attributing a failure. No raw errors leave the scanner.
        return dict(requests=[], content_receipts=[], uncounted_timeouts=[], unresolved_400=0, incomplete=True)


def _scan(home, sid, report):
    home = Path(home).resolve()
    if not isinstance(sid, str) or not UUID.fullmatch(sid.removeprefix("session-")):
        return report
    journals = list((home / "sessions").glob("*/*/session.v4.jsonl"))
    selected = [p for p in journals if p.parent.name == sid and p.resolve() == p]
    if len(selected) != 1:
        return report
    native = rows(selected[0], tuple(json.dumps(k).encode() for k in EVENTS))
    first = next(native, (None, {}, None))
    if first[0] != 0 or (first[1].get("type"), first[1].get("id"), first[1].get("cwd")) != (
            "session", sid, str(home.parent / "agent-workspace")):
        return report
    pin = home / "rax-session.json"
    if pin.exists() and json.loads(pin.read_bytes()).get("session_id") != sid:
        return report
    unique = len(journals) == 1
    wires = []
    multiplicity = Counter()
    for offset, row, sha in rows(home / "request-audit.jsonl"):
        when = milliseconds(row.get("at"))
        if when is None:
            return report  # Cannot exclude an unidentified POST from other requests' time windows.
        ident = row.get("request_id")
        if ident is not None:
            if not isinstance(ident, str) or not UUID.fullmatch(ident):
                ident = None
                row = {}
            else:
                multiplicity[ident] += 1
        scoped = row.get("session_id") == sid or (unique and row.get("session_id") is None)
        valid = scoped and sha and (row.get("endpoint"), row.get("model"), row.get("output_limit_mode"),
                                    row.get("output_limit_fields")) == (ENDPOINT + "/chat/completions", MODEL, "provider-default", [])
        valid = valid and "max_tokens" in row and row["max_tokens"] is None and not {"max_completion_tokens","max_output_tokens"}.intersection(row)
        wires.append((when, ident, dict(request_at_ms=when, wire_offset=offset, wire_sha256=sha) if valid else None))
    if not wires:
        return report
    times = [w[0] for w in wires]
    if times != sorted(times):
        return report
    direct = defaultdict(set)
    for _, row, _ in rows(home / "rax-gateway-http.jsonl"):
        ident = row.get("request_id")
        if not isinstance(ident, str) or multiplicity[ident] != 1 or row.get("session_id") not in (None, sid):
            continue
        status, error, at = row.get("http_status"), row.get("error_code"), milliseconds(row.get("at"))
        if at is not None:
            direct[ident].add((status if type(status) is int else None, error if error in TIMEOUTS else None, at))

    def settled(index):
        start, ident, record = wires[index]
        if not record or (ident is not None and multiplicity[ident] != 1):
            return None, None
        replies = {(status, error) for status, error, at in direct.get(ident, ()) if at >= start}
        if len(replies) > 1:
            return None, None
        return record, next(iter(replies), (None, None))

    attributed = {}
    resolved_noncontent = set()
    active_step = active_summary = None
    seq = -1
    for offset, event, sha in native:
        kind, data = event.get("type"), event.get("data") or {}
        if kind == "session":
            return report
        when, number = event.get("time"), event.get("seq")
        if not isinstance(data, dict) or type(when) is not int or type(number) is not int or number <= seq:
            active_step = active_summary = None
            continue
        seq = number
        phase = failure = None
        if kind == "step/start":
            active_step = (data.get("turn"), data.get("step"), when)
        elif kind == "compaction/start":
            active_step = None
            active_summary = (data.get("compactionId"), data.get("turn"), when)
        elif kind == "compaction/end":
            if active_summary and active_summary[0] is not None and active_summary[:2] == (data.get("compactionId"), data.get("turn")):
                phase = active_summary
                failure = dict(message=data.get("error"))
            active_step = active_summary = None
        elif kind == "assistant/attempt":
            if not active_summary and active_step and active_step[:2] == (data.get("turn"), data.get("step")):
                phase = active_step
                active_step = (*phase[:2], when)
                stream = data.get("stream")
                tail = stream[-1] if isinstance(stream, list) and stream and isinstance(stream[-1], dict) else {}
                chunk = tail.get("chunk") or {}
                reason = chunk.get("reason") or {}
                if tail.get("type") == "chunk" and chunk.get("type") == "finish":
                    failure = reason.get("failure") or {} if reason.get("kind") == "error" else {}
        else:
            active_step = None
            if kind in ("turn/start", "turn/end"):
                active_summary = None
        if not phase or not isinstance(failure, dict):
            continue
        left, right = bisect_left(times, phase[2]), bisect_right(times, when)
        if right != left + 1 or left in attributed:
            continue
        record, reply = settled(left)
        if record is not None:
            if reply[0] == 400 and explicit_noncontent_400(failure):
                resolved_noncontent.add(left)
            attributed[left] = (classify(failure, reply[0], summary=kind == "compaction/end"),
                                dict(native_event=kind, native_seq=seq, native_offset=offset, native_sha256=sha))
    for index, (_, ident, _) in enumerate(wires):
        wire, response = settled(index)
        if wire is None:
            continue
        status, timeout = response
        tag, evidence = attributed.get(index, (None, {}))
        if status in (502, 503, 504):
            tag = f"HTTP_{status}"
        elif status == 400 and tag != "HTTP_400_CONTENT":
            report["unresolved_400"] += index not in resolved_noncontent
            tag = None
        elif status is not None and (status != 400 or tag != "HTTP_400_CONTENT"):
            tag = None
        elif timeout:
            tag = timeout
        bucket = ("requests" if tag in RETRYABLE else "content_receipts" if tag == "HTTP_400_CONTENT"
                  else "uncounted_timeouts" if tag in TIMEOUTS or tag == "STREAM_IDLE_TIMEOUT" else None)
        if bucket:
            row = dict(wire, category=tag, **evidence)
            if ident is not None:
                row["request_id"] = ident
            report[bucket].append(row)
    return report
