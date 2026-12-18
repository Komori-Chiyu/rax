"""Authorize a longer provider stream watchdog only on a natural matched-study DSH resume."""

from bisect import bisect_left, bisect_right
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from harness.deepseek_cli.idle_resume import (
    AUTHORIZATION,
    IDLE_MS,
    STARTUP,
    digest,
    profile_lock,
    write_profile,
)
from services.controller.storage import persist
from services.benchmarks import BENCHMARKS
from services.libero_pro.tasks import FAIR_VARIANTS

MESSAGE = "pi-ai stream idle timeout after 300000ms"
MODEL = "deepseek-v4.1-flash-1017"
ENDPOINT = os.environ.get("RAX_FAIR_BASE_URL", "https://models.example.invalid/v1").rstrip("/")
_route = urlsplit(ENDPOINT)
if (_route.scheme != "https" or not _route.hostname or _route.username is not None
        or _route.password is not None or _route.query or _route.fragment):
    raise ValueError("Use a clean HTTPS base URL for RAX_FAIR_BASE_URL")
_AUTHORITY = f"{_route.hostname}:{_route.port or 443}"
RECEIPT = "rax-fair-idle-evidence.json"
BINDING = "RAX_FAIR_IDLE_CONDITION"
ATTEMPT = "RAX_FAIR_IDLE_ATTEMPT"
LIMIT = 12 * 1024**2
HEADERS_POLICY = "response-headers-policy.json"
HEADERS_AUTHORIZATION = "response-headers-authorization.json"
TRANSPORT_AUTHORIZATION = "response-headers-transport-authorization.json"
TRANSPORT_STARTUP = "rax-fair-headers-startup.json"


def fair_variant(benchmark, development, formal):
    bench = BENCHMARKS.get(benchmark)
    if (bench and type(development) is int and type(formal) is int
            and (development, formal) in bench.robot.get('fair_campaign_collections', ())):
        return FAIR_VARIANTS[development]
    return None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def entries(path, prefix=None):
    """Offsets and bounded complete lines; discard image/tool records without logging content."""
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            head = stream.readline(4096)
            if not head:
                break
            keep = prefix is None or any(p in head for p in prefix)
            parts = [head] if keep else []
            tail = head
            while not tail.endswith(b"\n"):
                tail = stream.readline(65536)
                if not tail:
                    return
                if keep and stream.tell() - offset <= LIMIT:
                    parts.append(tail)
                else:
                    parts, keep = [], False
            if not keep:
                if prefix is None or (prefix and any(p in head for p in prefix)):
                    yield offset, {}, None
                continue
            raw = b"".join(parts)
            yield offset, json.loads(raw), sha256(raw).hexdigest()


def native_transport(failure):
    code, message = failure.get("code"), failure.get("message")
    if not isinstance(message, str):
        return None
    if code == "TIMEOUT" and re.search(r"\bUND_ERR_HEADERS_TIMEOUT\b", message):
        return "UND_ERR_HEADERS_TIMEOUT"
    status = re.match(r"^(?:HTTP(?: error)?\s*[:=]?\s*|status(?: code)?\s*[:=]?\s*)?(429|502|503|504)\b", message, re.I)
    if status and code == ("RATE_LIMIT" if status[1] == "429" else "SERVER"):
        return "HTTP_" + status[1]
    if code == "TRANSPORT":
        known = re.search(r"\b(ECONNRESET|ECONNREFUSED|EHOSTUNREACH|ENETUNREACH|EAI_AGAIN|EPIPE|UND_ERR_SOCKET)\b", message)
        if known:
            return known[1]
        if re.fullmatch(r"(?:Connection reset by peer|fetch failed|socket hang up|peer closed connection)\.?", message, re.I):
            return "TRANSPORT"
    return None


class LastTransportTurn:
    """Only the last provider POST, its own native attempt and that turn's final error can qualify."""
    def __init__(self, wires, journal, retry_since=None):
        self.wire = wires[-1]
        self.wires = wires
        self.times = [w["request_at_ms"] for w in wires]
        require(self.times == sorted(self.times), "Out-of-order provider audit")
        self.journal = journal
        self.retry_since = retry_since
        self.watchdogs = []
        self.step = self.after = self.attempt = self.proof = None

    def request(self, when):
        if self.step is None or type(self.after) is not int or type(when) is not int:
            return None
        left, right = bisect_left(self.times, self.after), bisect_right(self.times, when)
        if right == left + 1 and (self.retry_since is None or self.times[left] >= self.retry_since):
            return self.wires[left]
        return None

    def _scheduler_transport(self, failure):
        if (self.retry_since is not None and failure.get("code") == "TIMEOUT"
                and failure.get("message") == "Request timed out.: Connect Timeout Error "
                    f"(attempted address: {_AUTHORITY}, timeout: 10000ms) (UND_ERR_CONNECT_TIMEOUT)"):
            return "UND_ERR_CONNECT_TIMEOUT"
        return native_transport(failure)

    def observe(self, kind, data, seq, when, offset, sha):
        self.proof = None
        key = (data.get("turn"), data.get("step"))
        if kind == "step/start":
            self.step, self.after, self.attempt = key, when, None
            self.watchdogs.clear()
        elif kind == "assistant/attempt":
            stream = data.get("stream")
            tail = stream[-1] if isinstance(stream, list) and stream and isinstance(stream[-1], dict) else {}
            chunk = tail.get("chunk") or {}
            reason = chunk.get("reason") or {}
            failure = (reason.get("failure") or {}) if (tail.get("type"), chunk.get("type"), reason.get("kind")) == (
                "chunk", "finish", "error") else {}
            fault = self._scheduler_transport(failure)
            wire = self.request(when) if self.step == key else None
            self.attempt = None
            idle_ms = watchdog_ms(failure) if self.retry_since is not None else None
            if wire:
                request = dict(wire, turn=key[0], step=key[1], seq=seq, native_offset=offset,
                               native_sha256=sha, settled_at_ms=when)
                elapsed = when - wire["request_at_ms"]
                if idle_ms and elapsed >= idle_ms - 1000:
                    if self.watchdogs and self.watchdogs[-1]["wire_offset"] == wire["wire_offset"]:
                        self.watchdogs.clear()
                    self.watchdogs = [*self.watchdogs[-1:], dict(request, transport="stream_idle")]
                else:
                    self.watchdogs.clear()
                if fault and (fault != "UND_ERR_HEADERS_TIMEOUT" or elapsed >= 299000):
                    request["transport"] = fault
                self.attempt = failure, request
            else:
                self.watchdogs.clear()
            self.after = when
        elif kind == "turn/end":
            reason = data.get("reason") or {}
            failure = reason.get("error") or {}
            requests = []
            idle_ms = watchdog_ms(failure) if self.retry_since is not None else None
            if self.step and key[0] == self.step[0] and reason.get("kind") == "error" and self.attempt:
                prior, request = self.attempt
                if (request["wire_offset"] == self.wire["wire_offset"] and when >= request["settled_at_ms"]):
                    if (self._scheduler_transport(failure) and request.get("transport") and prior.get("code") == failure.get("code")
                            and prior.get("message") == failure.get("message")):
                        requests = [request]
                    elif idle_ms and (not prior or prior == failure) and when-request["request_at_ms"] >= idle_ms-1000:
                        requests = [dict(request, transport="stream_idle")]
                    elif len(self.watchdogs) == 2 and generic_terminal(failure):
                        requests = self.watchdogs.copy()
            elif self.step and key[0] == self.step[0] and reason.get("kind") == "error" and idle_ms:
                # The watchdog can throw before the native attempt has a finish chunk.
                wire = self.request(when)
                if wire == self.wire and when-wire["request_at_ms"] >= idle_ms-1000:
                    requests = [dict(wire, turn=key[0], step=self.step[1], settled_at_ms=when, transport="stream_idle")]
            if requests:
                self.proof = dict(source="native_transport_turn_end", file=self.journal, requests=requests,
                    terminal_seq=seq, terminal_offset=offset, terminal_sha256=sha, terminal_at_ms=when)
            self.step = self.after = self.attempt = None
            self.watchdogs.clear()
        else:
            self.step = self.after = self.attempt = None
            self.watchdogs.clear()


def watchdog_ms(failure):
    if failure.get("code") == "TIMEOUT":
        for duration in (300000, 600000):
            if failure.get("message") == f"pi-ai stream idle timeout after {duration}ms":
                return duration
    return None


def explicit_nonretry_error(message):
    return bool(re.search(r"(?:^(?:Error:\s*)?|\b(?:HTTP(?: error)?|status(?: code)?)\s*[:=]?\s*)4(?!29)\d\d\b|"
        r"\b(?:invalid[_ ]request|invalid (?:API key|credentials)|authentication (?:error|failed)|unauth(?:orized|enticated)|forbidden|"
        r"inappropriate content|content[_ ](?:filter|policy)|context[_ ](?:length|window)|"
        r"quota exceeded|insufficient[_ ]quota|(?:output.)?token limit|max.tokens|truncated the response)\b", str(message), re.I))


def generic_terminal(failure):
    message = failure.get("message")
    return (failure.get("code") in {"UNKNOWN", "PI_AI_ERROR"} and isinstance(message, str)
            and not explicit_nonretry_error(message)
            and re.fullmatch(r"(?:(?:(?:llm|model|provider|upstream|api|unknown|generic|internal)\s+)*"
                             r"(?:request|stream)?\s*(?:failed|error|failure)|unknown(?: error)?)\.?",
                             message.strip(), re.I) is not None)


def evidence(home, sid, *, include_transport=False, latest_retry_since=None):
    require(
        re.fullmatch(r"(?:session-)?[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", sid),
        "Invalid DSH conversation identity",
    )
    files = list((home / "sessions").glob(f"*/{sid}/session.v4.jsonl"))
    if not files or not (home / "request-audit.jsonl").is_file():
        return None
    require(len(files) == 1 and files[0].resolve() == files[0], "Ambiguous native conversation")
    if include_transport or latest_retry_since is not None:
        # An interrupted tail may contain a newer turn or POST. Older completed
        # evidence cannot qualify as the most recent failure in this case.
        for log in (files[0], home / "request-audit.jsonl"):
            with log.open("rb") as stream:
                if stream.seek(0, os.SEEK_END) == 0:
                    return None
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    if latest_retry_since is not None:
                        return None
                    include_transport = False
    wires = []
    for offset, row, sha in entries(home / "request-audit.jsonl"):
        require(
            (
                row.get("endpoint"),
                row.get("model"),
                row.get("output_limit_mode"),
                row.get("output_limit_fields"),
            )
            == (ENDPOINT + "/chat/completions", MODEL, "provider-default", [])
            and "max_tokens" in row
            and row["max_tokens"] is None
            and not {"max_output_tokens", "max_completion_tokens"}.intersection(row),
            "Wire provider or field policy mismatch",
        )
        at = row["at"]
        require(type(at) in (int, float) and math.isfinite(at) and at > 0, "Invalid wire request timestamp")
        wires.append({"wire_offset": offset, "wire_sha256": sha, "request_at_ms": round(at * 1000)})
    if not wires:
        return None
    kinds = (
        "session",
        "step/start",
        "assistant/attempt",
        "assistant/message",
        "turn/end",
        "compaction/start",
    )
    if latest_retry_since is not None:
        kinds += ("turn/start",)
    prefix = tuple(json.dumps(s).encode() for s in kinds)
    verified = False
    current = None
    prior_seq = -1
    attempts = []
    transport = (LastTransportTurn(wires, str(files[0].relative_to(home)), latest_retry_since)
                 if include_transport or latest_retry_since is not None else None)
    for offset, row, sha in entries(files[0], prefix):
        kind = row.get("type")
        if offset == 0:
            require(
                kind == "session"
                and row.get("id") == sid
                and row.get("cwd") == str(home.parent / "agent-workspace"),
                "Native conversation header mismatch",
            )
            verified = True
            continue
        require(verified and kind != "session", "Mixed native sessions")
        if transport and kind in kinds:
            transport.observe(kind, row.get("data") or {}, row.get("seq"), row.get("time"), offset, sha)
        elif transport and not row:
            transport.observe(None, {}, None, None, offset, sha)
        if kind not in ("step/start", "assistant/attempt", "turn/end"):
            current = None
            continue
        data = row.get("data") or {}
        seq, when = row.get("seq"), row.get("time")
        require(
            type(seq) is int and seq > prior_seq and type(when) is int and when > 0,
            "Invalid native event boundary",
        )
        prior_seq = seq
        if latest_retry_since is not None:
            # A scheduler decision is made at EOF, after every later wire, success,
            # normal turn or non-retryable error has had a chance to supersede it.
            continue
        turn = data.get("turn")
        if kind == "turn/end":
            reason = data.get("reason") or {}
            failure = reason.get("error") or {}
            if (
                type(turn) is int
                and reason.get("kind") == "error"
                and failure.get("code") == "TIMEOUT"
                and failure.get("message") == MESSAGE
            ):
                # Source-level emitter in this exact session; require the latest audited provider
                # call at its finish to predate the actual 300s watchdog (allow log clock jitter).
                before = [w for w in wires if w["request_at_ms"] <= when]
                if before and when - before[-1]["request_at_ms"] >= 299000:
                    return {
                        "source": "native_turn_end",
                        "requests": [
                            dict(
                                before[-1],
                                turn=turn,
                                seq=seq,
                                native_offset=offset,
                                native_sha256=sha,
                                settled_at_ms=when,
                            )
                        ],
                        "file": str(files[0].relative_to(home)),
                    }
            current = None
            continue
        key = (turn, data.get("step"))
        require(all(type(value) is int for value in key), "Invalid native step identity")
        previous = current
        current = (key, when)
        if kind == "step/start" or not previous or previous[0] != key or previous[1] >= when:
            continue
        stream = data.get("stream")
        tail = stream[-1] if isinstance(stream, list) and stream and isinstance(stream[-1], dict) else {}
        chunk = tail.get("chunk") or {}
        reason = chunk.get("reason") or {}
        failure = reason.get("failure") or {}
        if (
            tail.get("type"),
            chunk.get("type"),
            reason.get("kind"),
            failure.get("code"),
            failure.get("message"),
        ) != ("chunk", "finish", "error", "TIMEOUT", MESSAGE):
            continue
        matches = [w for w in wires if previous[1] <= w["request_at_ms"] <= when]
        if len(matches) != 1 or when - matches[0]["request_at_ms"] < 299000:
            continue
        wire = matches[0]
        if any(
            x["wire_offset"] == wire["wire_offset"] or x["request_at_ms"] == wire["request_at_ms"]
            for x in attempts
        ):
            continue
        attempts.append(
            dict(
                wire,
                turn=turn,
                step=key[1],
                seq=seq,
                native_offset=offset,
                native_sha256=sha,
                settled_at_ms=when,
            )
        )
        if len(attempts) == 2:
            return {
                "source": "native_assistant_attempts",
                "requests": attempts,
                "file": str(files[0].relative_to(home)),
            }
    proof = transport.proof if transport else None
    if proof and proof["requests"][-1].get("transport") == "UND_ERR_CONNECT_TIMEOUT":
        # Scheduler-only continuation of the same native session. A timeout is
        # not an HTTP response and does not count towards a candidate rewind.
        from harness.deepseek_cli.gateway_errors import scan
        if latest_retry_since is None or len(proof["requests"]) != 1:
            return None
        event = proof["requests"][0]
        report = scan(home, sid)
        last = report.get("uncounted_timeouts", [])[-1:]
        if report.get("incomplete") or not last or last[0].get("category") != event["transport"]:
            return None
        item = last[0]
        fields = ("wire_offset", "wire_sha256", "native_offset", "native_sha256", "request_at_ms")
        if (not item.get("request_id") or item.get("native_event") != "assistant/attempt"
                or any(item.get(f) != event[f] for f in fields)
                or item.get("native_seq") != event["seq"]
                or event["settled_at_ms"] - event["request_at_ms"] < 9900):
            return None
        replies = [row for _, row, _ in entries(home / "rax-gateway-http.jsonl")
                   if row.get("request_id") == item["request_id"]]
        if (len(replies) != 1 or replies[0].get("http_status") is not None
                or replies[0].get("session_id") not in (None, sid)
                or replies[0].get("error_code") != event["transport"]
                or not event["request_at_ms"] <= round(replies[0]["at"] * 1000) <= proof["terminal_at_ms"]):
            return None
    return proof


def response_headers_policy(folder):
    study = folder.parent.parent
    policy_path = study / HEADERS_POLICY
    if not policy_path.exists():
        return None
    policy = read(policy_path)
    require(
        policy.get("schema") == 1
        and policy.get("activation") == "same_conversation_natural_resume"
        and policy.get("endpoint") == ENDPOINT + "/chat/completions"
        and policy.get("model") == MODEL
        and policy.get("headers_timeout_ms") == 600000
        and policy.get("manifest_sha256") == digest(study / "manifest.json"),
        "Response headers policy does not match the frozen campaign",
    )
    return policy


def authorize_response_headers(folder, receipt, origin):
    """Pin the study's opt-in to this interrupted conversation before its next child starts."""
    policy = response_headers_policy(folder)
    if not policy:
        return
    marker = dict(schema=1, condition=receipt["condition"], run_root=receipt["run_root"],
                  session_id=receipt["session_id"], headers_timeout_ms=policy["headers_timeout_ms"],
                  idle_evidence_sha256=digest(origin))
    target = folder / HEADERS_AUTHORIZATION
    if target.exists():
        require(read(target) == marker, "Response headers approval belongs to a different retry")
    else:
        persist(target, marker)


def headers_only_startup(folder, config, home, sid, number, entry, profile_path, proof):
    """Record this native transport recovery without writing a stream watchdog or the model profile."""
    policy = response_headers_policy(folder)
    if not policy:
        return None
    study = folder.parent.parent
    condition = entry["id"]
    matching = [c for c in read(study / "manifest.json")["conditions"]
                if isinstance(c, dict) and c.get("id") == condition]
    perturbation = fair_variant(config.benchmark, config.eval_seed, config.formal_collection)
    require(len(matching) == 1 and condition == f"{config.task}_{perturbation}"
            and all(matching[0].get(k) == v for k, v in {
                "task": config.task, "perturbation": perturbation, "dev_collection": config.eval_seed,
                "formal_collection": config.formal_collection}.items()), "Headers recovery condition not in manifest")
    identity = dict(schema=1, session_id=sid, condition=condition, run_root=str(home.parent),
                    task=config.task, config_sha256=entry["config_sha256"], model=MODEL, endpoint=ENDPOINT)
    marker = dict(identity, headers_timeout_ms=policy["headers_timeout_ms"],
                  policy_sha256=digest(study / HEADERS_POLICY), manifest_sha256=policy["manifest_sha256"])
    target = folder / TRANSPORT_AUTHORIZATION
    if target.exists():
        require(read(target) == marker, "Headers transport authorization belongs to another retry")
    else:
        persist(target, marker)
    directory = home / "rax-fair-headers-evidence"
    directory.mkdir(exist_ok=True, mode=0o700)
    origin = directory / (proof["terminal_sha256"] + ".json")
    value = dict(identity, wire_output_limit="provider-default", wire_output_fields=[], failure_evidence=proof)
    if origin.exists():
        require(read(origin) == value, "Native headers recovery evidence changed")
    else:
        persist(origin, value)
    started = dict(identity, launcher_attempt=number, authorization_sha256=digest(target),
                   native_terminal_sha256=proof["terminal_sha256"], transport_evidence_sha256=digest(origin),
                   profile_sha256=digest(profile_path), pid=os.getpid(),
                   boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                   boot_ticks=math.ceil(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK")),
                   wire_bytes=(home / "request-audit.jsonl").stat().st_size, written_at=time.time())
    persist(home / TRANSPORT_STARTUP, started)
    return dict(session_id=sid, launcher_attempt=number, startup=started, evidence_sha256=digest(origin),
                source="native_transport_turn_end")


def qualify(config, home, sid):
    """Returns startup proof when a retry is authorized; never launches or interrupts any process."""
    if not sid or not os.environ.get(BINDING):
        return None
    root = config.root.resolve()
    if (
        fair_variant(config.benchmark, config.eval_seed, config.formal_collection) is None
        or config.agent_cli != "dsh"
        or config.agent_provider != "custom-chat"
        or os.environ.get("RAX_DSH_CHAT_MAX_OUTPUT_TOKENS") != "provider-default"
    ):
        return None
    condition = os.environ[BINDING]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", condition), "Invalid fair recovery condition")
    require(condition == f"{config.task}_{fair_variant(config.benchmark, config.eval_seed, config.formal_collection)}",
            "Retry collections differ from the condition")
    folder = root.parent.parent / "fair-campaign/conditions" / condition
    entry = read(folder / "session.json")
    number = int(os.environ[ATTEMPT])
    require(
        home == root / "dsh-home"
        and entry["session"] == str(root)
        and entry["id"] == condition
        and entry["config_sha256"] == digest(root / "operator-input.json")
        and number >= 1
        and read(folder / "attempts.json")["attempts"][-1]["number"] == number,
        "Campaign attempt binding changed",
    )
    path = home / "profiles/headless/cordis.patch.yml"
    with profile_lock(home):
        # This proof belongs to one next child. A voluntary continuation must never
        # inherit a preceding native transport recovery from its long-lived Python launcher.
        (home / TRANSPORT_STARTUP).unlink(missing_ok=True)
        require(read(home / "rax-session.json")["session_id"] == sid, "Saved DSH conversation differs")
        state = read(root / "state.json")
        if (
            state.get("formal_reserved")
            or state.get("submission")
            or (root / "exploration-complete.json").exists()
        ):
            return None
        rows = read(path)
        route = next(row["config"]["providers"]["rax-model"] for row in rows if row.get("id") == "llm-pi-ai")
        require(
            route["api"] == "openai-completions"
            and route["baseURL"] == ENDPOINT
            and route["models"][0]["id"] == MODEL,
            "Retry provider differs",
        )
        origin = home / RECEIPT
        auth = home / AUTHORIZATION
        if not origin.exists():
            require(
                not auth.exists() and route.get("streamIdleTimeoutMs", 300000) == 300000,
                "Unattributed stream watchdog authorization",
            )
            proof = evidence(home, sid, include_transport=(folder.parent.parent / HEADERS_POLICY).is_file())
            if not proof:
                return None
            if proof["source"] == "native_transport_turn_end":
                return headers_only_startup(folder, config, home, sid, number, entry, path, proof)
            persist(
                origin,
                dict(
                    schema=1,
                    run_root=str(root),
                    condition=condition,
                    task=config.task,
                    config_sha256=entry["config_sha256"],
                    session_id=sid,
                    launcher_attempt=number,
                    model=MODEL,
                    endpoint=ENDPOINT,
                    previous_idle_ms=300000,
                    idle_ms=IDLE_MS,
                    prior_profile_sha256=digest(path),
                    wire_output_limit="provider-default",
                    wire_output_fields=[],
                    failure_evidence=proof,
                ),
            )
        receipt = read(origin)
        require(
            receipt["session_id"] == sid
            and receipt["config_sha256"] == entry["config_sha256"]
            and receipt["condition"] == condition
            and receipt["run_root"] == str(root)
            and receipt["task"] == config.task
            and 1 <= receipt["launcher_attempt"] <= number,
            "Stored evidence belongs to another study or conversation",
        )
        anchor = {
            k: receipt[k]
            for k in (
                "schema",
                "run_root",
                "task",
                "config_sha256",
                "session_id",
                "launcher_attempt",
                "model",
                "endpoint",
                "idle_ms",
            )
        }
        anchor.update(receipt_sha256=digest(origin), fair_receipt=RECEIPT)
        if auth.exists():
            require(read(auth) == anchor, "Watchdog authorization changed")
        else:
            require(
                route.get("streamIdleTimeoutMs", 300000) == 300000, "Watchdog changed before authorization"
            )
            persist(auth, anchor)
        authorize_response_headers(folder, receipt, origin)
    # The shared writer locks again and checks the entire binding. The natural CLI child is
    # not started until this call returns. Subsequent observed POST offsets are after this baseline.
    write_profile(path, rows, config, home, sid)
    started = read(home / STARTUP)
    require(
        started["session_id"] == sid
        and started["authorization_sha256"] == digest(auth)
        and started["profile_sha256"] == digest(path),
        "Native startup receipt differs",
    )
    return {
        "session_id": sid,
        "launcher_attempt": number,
        "startup": started,
        "evidence_sha256": digest(origin),
    }


def on_resume(config, home, sid):
    if not sid or not os.environ.get(BINDING):
        return None
    try:
        return qualify(config, home, sid)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        # Negative and incomplete evidence leave the standard retry intact. Once an
        # authorization exists a binding failure must not start a 600s child.
        if (home / AUTHORIZATION).exists() or (home / RECEIPT).exists():
            raise
        persist(
            home / "rax-fair-idle-ineligible.json",
            {"session_id": sid, "error_type": type(exc).__name__, "idle_ms": 300000},
        )
        return None


def child_started(home, proof, pid):
    if proof is not None:
        name = ("rax-fair-headers-launches.jsonl" if proof.get("source") == "native_transport_turn_end"
                else "rax-fair-idle-launches.jsonl")
        with (home / name).open("a") as log:
            log.write(json.dumps(dict(proof, child_pid=pid), sort_keys=True) + "\n")
            log.flush()
            os.fsync(log.fileno())
