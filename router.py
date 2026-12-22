"""Router implementation: quota-based load balancing and proxying across workers."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from flask import Blueprint, Response, jsonify, request
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, best_match
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012
import requests

from alerts import RouterAlerts
from config import BACKEND_AGY, BACKEND_CODEX, InterleaveConfig, WorkerTarget
from fallback import FallbackConfig, FallbackError, call_openai_fallback, schema_is_strict_compatible

logger = logging.getLogger("llm-router.router")


@dataclass
class WorkerStatus:
    target: WorkerTarget
    is_online: bool
    status_code: int = 0
    error: Optional[str] = None
    gemini_weekly: float = 0.0
    gemini_5h: float = 0.0
    claude_weekly: float = 0.0
    claude_5h: float = 0.0
    raw_limits: Optional[Dict[str, Any]] = None
    # A Codex worker's own quota (its /codex/limits group `codex`); agy workers leave them at 0.
    codex_weekly: float = 0.0
    codex_5h: float = 0.0

    def quota(self, quota_group: str) -> Tuple[float, float]:
        """(weekly remaining, 5h remaining) that decide this worker's eligibility for a call of `quota_group`.
        A Codex worker answers every call with its configured model, so its own codex quota decides."""
        if self.target.backend == BACKEND_CODEX:
            return self.codex_weekly, self.codex_5h
        if quota_group == "gemini":
            return self.gemini_weekly, self.gemini_5h
        return self.claude_weekly, self.claude_5h

    def to_dict(self) -> Dict[str, Any]:
        if self.target.backend == BACKEND_CODEX:
            return {
                "host": self.target.name,
                "backend": BACKEND_CODEX,
                "online": self.is_online,
                "status_code": self.status_code,
                "error": self.error,
                "quotas": {
                    "codex": {
                        "weekly_remaining": self.codex_weekly,
                        "five_hour_remaining": self.codex_5h,
                    },
                },
            }
        return {
            "host": self.target.name,
            "online": self.is_online,
            "status_code": self.status_code,
            "error": self.error,
            "quotas": {
                "gemini": {
                    "weekly_remaining": self.gemini_weekly,
                    "five_hour_remaining": self.gemini_5h,
                },
                "claude_gpt": {
                    "weekly_remaining": self.claude_weekly,
                    "five_hour_remaining": self.claude_5h,
                },
            },
        }


def poll_worker_limits(worker: WorkerTarget, timeout: float = 4.0) -> WorkerStatus:
    """Query /limits endpoint of a worker target."""
    url = worker.limits_url
    try:
        resp = requests.get(
            url,
            auth=(worker.user, worker.password),
            timeout=timeout,
            headers={"User-Agent": "llm-router/1.0"}
        )
        if resp.status_code != 200:
            return WorkerStatus(
                target=worker,
                is_online=False,
                status_code=resp.status_code,
                error=f"HTTP {resp.status_code}: {resp.text[:100]}"
            )

        data = resp.json()
        groups = data.get("groups", {})
        if worker.backend == BACKEND_CODEX:
            codex_info = groups.get("codex", {})
            return WorkerStatus(
                target=worker,
                is_online=True,
                status_code=200,
                codex_weekly=float(codex_info.get("weekly_remaining", 0.0)),
                codex_5h=float(codex_info.get("five_hour_remaining", 0.0)),
                raw_limits=data
            )
        gemini_info = groups.get("gemini", {})
        claude_info = groups.get("claude_gpt", {})

        return WorkerStatus(
            target=worker,
            is_online=True,
            status_code=200,
            gemini_weekly=float(gemini_info.get("weekly_remaining", 0.0)),
            gemini_5h=float(gemini_info.get("five_hour_remaining", 0.0)),
            claude_weekly=float(claude_info.get("weekly_remaining", 0.0)),
            claude_5h=float(claude_info.get("five_hour_remaining", 0.0)),
            raw_limits=data
        )
    except requests.exceptions.RequestException as e:
        return WorkerStatus(
            target=worker,
            is_online=False,
            error=str(e)
        )
    except Exception as e:
        return WorkerStatus(
            target=worker,
            is_online=False,
            error=f"Unexpected error: {e}"
        )


def get_model_quota_group(model_name: str) -> str:
    """Determine quota bucket: 'gemini' or 'claude_gpt'."""
    m = (model_name or "").strip().lower()
    if m.startswith("gemini"):
        return "gemini"
    return "claude_gpt"


def select_best_workers(
    statuses: List[WorkerStatus],
    quota_group: str
) -> List[Tuple[WorkerStatus, float]]:
    """Filter and sort workers by availability for the given model group.

    Criteria:
    1. Worker must be online (status_code == 200)
    2. Weekly quota remaining must be > 0.001
    3. 5-hour quota remaining must be > 0.001
    4. Sorted descending by 5-hour remaining quota, with randomized tie-breaking for equal quotas
    """
    eligible: List[Tuple[WorkerStatus, float]] = []

    for ws in statuses:
        if not ws.is_online:
            continue

        weekly, five_hour = ws.quota(quota_group)

        # Must have non-zero weekly quota remaining
        if weekly <= 0.001:
            logger.info(
                "Skipping worker %s: weekly quota exhausted (%.2f%%)",
                ws.target.name, weekly * 100
            )
            continue

        # A worker with no 5h quota refuses the call with 429 (agy "Individual quota reached") and the
        # request goes to the paid fallback, though another worker still has quota: skip it.
        if five_hour <= 0.001:
            logger.info(
                "Skipping worker %s: 5h quota exhausted (%.2f%%)",
                ws.target.name, five_hour * 100
            )
            continue

        eligible.append((ws, five_hour))

    if not eligible:
        return []

    # Shuffle first so equal/tied quota tiers are distributed evenly
    random.shuffle(eligible)
    # Sort descending by 5-hour quota rounded to 2 decimals (1% tier)
    eligible.sort(key=lambda item: round(item[1], 2), reverse=True)
    return eligible


def unresolvable_ref(schema: Any) -> Optional[str]:
    """The first `$ref` of the schema that cannot be resolved inside the schema itself (None = all resolve).

    Validation raises on such a ref only when it meets an answer, so the request is refused before any call."""
    resolver = Registry().with_resource(
        "", Resource.from_contents(schema, default_specification=DRAFT202012)
    ).resolver()
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                try:
                    resolver.lookup(ref)
                except (Unresolvable, ValueError, LookupError, TypeError):
                    return ref
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def structured_output_refusal(content: bytes, validator: Draft202012Validator) -> Tuple[Any, Optional[str]]:
    """(worker's `status` field, why its 2xx answer to a json_schema request is not an answer — None if it is one).

    The answer counts only with a `structured_output` that the request's schema accepts; anything else
    is a refusal of that worker, the same as an HTTP or network failure."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError, RecursionError):
        return None, "body is not JSON"
    if not isinstance(data, dict):
        return None, "body is not a JSON object"
    status = data.get("status")
    if data.get("structured_output") is None:
        return status, "no structured_output"
    try:
        error = best_match(validator.iter_errors(data["structured_output"]))
    except Exception as e:  # a schema that passed check_schema can still break validation (self-ref loop, bad pointer)
        return status, f"json_schema validation failed: {type(e).__name__}: {str(e)[:150]}"
    if error is not None:
        where = "/".join(str(p) for p in error.absolute_path) or "<root>"
        return status, f"structured_output fails json_schema at {where}: {error.message[:150]}"
    return status, None


class WorkerLoad:
    """In-memory view of where this router process sends calls.

    Quota numbers reach the router with a delay, so several concurrent calls would all pick the
    same worker with the highest 5h quota. Picking under one lock by (calls in flight, 5h quota)
    spreads them. Nothing is persisted: after a restart the counters start empty.
    """

    def __init__(self) -> None:
        # A Condition: a call waiting for a slot below a worker's max_inflight sleeps on it until a release.
        self._lock = threading.Condition()
        self.inflight: Dict[str, int] = {}

    def acquire(self, ranked: List[Tuple[WorkerStatus, float]]) -> Tuple[WorkerStatus, float]:
        """Pick the best candidate of a non-empty `ranked` and count the call as in flight.

        Order: fewer calls in flight, then higher 5h quota (1 % tier).
        Equal candidates keep the order of `ranked`, which select_best_workers shuffled.
        """
        with self._lock:
            best = min(
                ranked,
                key=lambda item: (
                    self.inflight.get(item[0].target.name, 0),
                    -round(item[1], 2),
                ),
            )
            host = best[0].target.name
            self.inflight[host] = self.inflight.get(host, 0) + 1
            return best

    def release(self, host: str) -> None:
        with self._lock:
            self.inflight[host] -= 1
            self._lock.notify_all()

    def acquire_interleaved(
        self,
        ranked: List[Tuple[WorkerStatus, float]],
        rotation: "InterleaveRotation",
        exclude: Tuple[str, ...] = (),
        wait_until: Optional[float] = None,
    ) -> Optional[Tuple[WorkerStatus, float]]:
        """Interleave mode: the next candidate of `rotation` among `ranked` (minus `exclude`), counted as in
        flight; None when no candidate can take the call. Turn and pointers advance under the same lock as the
        in-flight count, so concurrent calls never take the same turn.

        Every candidate at its max_inflight: the call waits for a release until `wait_until` (time.monotonic();
        None = no waiting) and takes its turn only then, so a waiting call moves neither the turn nor a pointer."""
        by_name = {item[0].target.name: item for item in ranked if item[0].target.name not in exclude}
        with self._lock:
            def free(name: str) -> bool:
                item = by_name.get(name)
                if item is None:
                    return False
                cap = item[0].target.max_inflight
                return cap is None or self.inflight.get(name, 0) < cap

            waited = False
            while not any(free(name) for name in by_name):
                remaining = 0.0 if wait_until is None else wait_until - time.monotonic()
                if not by_name or remaining <= 0:
                    if waited:
                        logger.warning(
                            "No slot freed in time: every eligible worker is still at its max_inflight (%s)",
                            ", ".join(f"{n} {self.inflight.get(n, 0)}/{by_name[n][0].target.max_inflight}"
                                      for n in sorted(by_name)),
                        )
                    return None
                if not waited:
                    waited = True
                    logger.info(
                        "Every eligible worker is at its max_inflight (%s): waiting up to %.0f s for a free slot",
                        ", ".join(f"{n} {self.inflight.get(n, 0)}/{by_name[n][0].target.max_inflight}"
                                  for n in sorted(by_name)),
                        remaining,
                    )
                self._lock.wait(remaining)
            name = rotation.next_worker(free)
            if name is None:
                return None
            self.inflight[name] = self.inflight.get(name, 0) + 1
            return by_name[name]


class InterleaveRotation:
    """Turn order of the interleave mode, in memory only (a restart starts again from the first worker).

    Workers are grouped by backend in config order. Call k (counted from 0) is a codex turn when
    k % codex_every == codex_every - 1, otherwise an agy turn: with codex_every 2 and five agy workers the
    order is G1, C, G2, C, G3, C, G4, C, G5, C, G1, ... A turn takes the group's first worker, starting at the
    group's pointer, that can take a call (eligible: online, quota left, not in cooldown or exhausted; and below
    its max_inflight); the pointer then moves just past it. A worker that cannot take a call is skipped without
    losing its place in the cycle: when it is back, the pointer reaches it on its next pass, so it gets no burst
    of catch-up calls. A group with no free worker gives its turn to the other group. Not thread-safe by itself:
    WorkerLoad calls it under its lock."""

    def __init__(self, workers: List[WorkerTarget], config: InterleaveConfig) -> None:
        self.codex_every = config.codex_every
        self.groups: Dict[str, List[str]] = {
            backend: [w.name for w in workers if w.backend == backend] for backend in (BACKEND_AGY, BACKEND_CODEX)
        }
        self.pointers: Dict[str, int] = {BACKEND_AGY: 0, BACKEND_CODEX: 0}
        self.calls = 0

    def next_worker(self, free: Callable[[str], bool]) -> Optional[str]:
        turn = BACKEND_CODEX if self.calls % self.codex_every == self.codex_every - 1 else BACKEND_AGY
        self.calls += 1
        other = BACKEND_AGY if turn == BACKEND_CODEX else BACKEND_CODEX
        for backend in (turn, other):
            names = self.groups[backend]
            for step in range(len(names)):
                index = (self.pointers[backend] + step) % len(names)
                if free(names[index]):
                    self.pointers[backend] = (index + 1) % len(names)
                    return names[index]
        return None


# Interleave mode: worker attempts per call, the turn's worker plus one retry on the next one in the order.
INTERLEAVE_ATTEMPTS = 2

# Interleave mode: how long one call waits, over all its attempts, for a slot when every eligible worker is at its
# max_inflight. A worker with quota left that is merely busy is available: the client sends more calls at once
# (tester2: 8) than Codex's max_inflight (3), and with the agy workers out of quota the excess went straight to
# the paid fallback: 1204 of 3789 calls on 21.12.2026 while Codex had quota and was refusing nothing. A slot frees
# when a call in flight ends, at the latest after its timeout. The worst case of one /router/chat call is
# 4 s + this wait + INTERLEAVE_ATTEMPTS x timeout + fallback.timeout, and the client's HTTP timeout must cover it
# (tester2: 3700 s against 4 + 1800 + 2 x 600 + 600 = 3604 s).
SLOT_WAIT_SECONDS = 1800

# How long a worker that refused a call is left out of selection. A worker whose account is blocked
# (agy "Eligibility check failed": Google wants a captcha solved) answers /limits normally and keeps the
# highest 5h quota because it spends none, so without this pause it is picked for nearly every call and
# each one goes to the paid fallback. After the pause it gets a call again; a new refusal starts a new pause.
REFUSAL_COOLDOWN_SECONDS = 15 * 60

# How much of the worker's error text the cooldown record (and public /health) keeps.
REFUSAL_REASON_MAX_CHARS = 200


def worker_error_text(body: str) -> str:
    """The most telling part of a worker's error body: agy's stderr, else its `error` field, else the body."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        return body.strip()
    if isinstance(data, dict):
        details = data.get("details")
        for holder in (details, data):
            if isinstance(holder, dict):
                for key in ("stderr", "error"):
                    value = holder.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
    return body.strip()


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# A refusal whose text says the account's quota is used up (agy: "Individual quota reached ... Resets in
# 100h25m19s", RESOURCE_EXHAUSTED) is not a fault anyone can fix: the worker is left out of selection until the
# reset the text names, not for REFUSAL_COOLDOWN_SECONDS, so it does not take one probe call (and one paid
# fallback) every 15 minutes for days. The worker's /limits keeps showing 5h quota meanwhile, so neither
# selection nor the background poll can tell it recovered; only the reset time or a 2xx answer clears it.
QUOTA_EXHAUSTED_MARKERS = ("Individual quota reached", "RESOURCE_EXHAUSTED")
_QUOTA_RESET_RE = re.compile(r"Resets in\s*((?:\d+\s*[dhms]\s*)+)", re.IGNORECASE)
_QUOTA_RESET_PART_RE = re.compile(r"(\d+)\s*([dhms])", re.IGNORECASE)
_QUOTA_RESET_UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}

# Out-of-selection time when the text says the quota is exhausted but names no reset time.
QUOTA_EXHAUSTED_DEFAULT_SECONDS = 60 * 60

# Upper bound on a parsed reset time: the longest agy quota window is a week.
QUOTA_EXHAUSTED_MAX_SECONDS = 7 * 24 * 60 * 60


def quota_exhaustion(text: str) -> Optional[Tuple[int, bool]]:
    """(seconds until the quota resets, whether the text named that time) — None if the text is no quota exhaustion.

    An unparsed reset time gives QUOTA_EXHAUSTED_DEFAULT_SECONDS; a parsed one is capped at
    QUOTA_EXHAUSTED_MAX_SECONDS."""
    if not any(marker in text for marker in QUOTA_EXHAUSTED_MARKERS):
        return None
    match = _QUOTA_RESET_RE.search(text)
    if match is None:
        return QUOTA_EXHAUSTED_DEFAULT_SECONDS, False
    seconds = sum(
        int(value) * _QUOTA_RESET_UNIT_SECONDS[unit.lower()]
        for value, unit in _QUOTA_RESET_PART_RE.findall(match.group(1))
    )
    if seconds <= 0:
        return QUOTA_EXHAUSTED_DEFAULT_SECONDS, False
    return min(seconds, QUOTA_EXHAUSTED_MAX_SECONDS), True


# A refusal saying the worker's agy does not know the model it was sent (19.12.2026: agy 1.6.1 renamed the display
# name "Gemini 4 Hydrogen (Medium)" and every call failed for over an hour, all of them going to the paid fallback):
#   error: invalid model selection (--model "Gemini 4 Hydrogen (Medium)" --effort ""): model Gemini 4 Hydrogen
#   (Medium) is not recognized as a known model or custom model in settings
# The worker gets the ordinary cooldown; the router also sends one alert per worker and model name.
MODEL_NOT_RECOGNIZED_MARKERS = ("invalid model selection", "is not recognized as a known model")
_REJECTED_MODEL_FLAG_RE = re.compile(r'--model\s+"([^"]+)"')
# The greedy prefix makes the match start at the last "model" before the phrase.
_REJECTED_MODEL_PHRASE_RE = re.compile(r".*\bmodel\s+(.+?)\s+is not recognized", re.DOTALL)


def model_not_recognized(text: str) -> Optional[str]:
    """The model name a refusal says the worker does not recognize ("" if the text names none), None if it is
    no such refusal."""
    if not any(marker in text for marker in MODEL_NOT_RECOGNIZED_MARKERS):
        return None
    for regex in (_REJECTED_MODEL_FLAG_RE, _REJECTED_MODEL_PHRASE_RE):
        match = regex.search(text)
        if match is not None:
            return match.group(1).strip()
    return ""


class RefusalCooldown:
    """In-memory record of workers out of selection after a refusal, per router process: an ordinary
    refusal for REFUSAL_COOLDOWN_SECONDS, an exhausted account quota until its reset.

    Nothing is persisted: after a restart every worker is eligible again.
    """

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self.clock = clock
        # worker name -> (refused at, out of selection until, reason, quota exhausted)
        self._refused: Dict[str, Tuple[float, float, str, bool]] = {}

    def record(self, host: str, reason: str) -> None:
        """An ordinary refusal: out of selection for REFUSAL_COOLDOWN_SECONDS."""
        with self._lock:
            now = self.clock()
            self._refused[host] = (now, now + REFUSAL_COOLDOWN_SECONDS, reason, False)

    def record_exhausted(self, host: str, reason: str, seconds: float) -> float:
        """An exhausted account quota: out of selection for `seconds`. Returns the moment it ends."""
        with self._lock:
            now = self.clock()
            self._refused[host] = (now, now + seconds, reason, True)
            return now + seconds

    def clear(self, host: str) -> None:
        with self._lock:
            self._refused.pop(host, None)

    def _current(self, exhausted: bool) -> List[Dict[str, str]]:
        now = self.clock()
        with self._lock:
            for host in [h for h, (_, until, _, _) in self._refused.items() if now >= until]:
                del self._refused[host]
            return [
                {
                    "host": host,
                    "since": _iso_utc(since),
                    "until": _iso_utc(until),
                    "reason": reason,
                }
                for host, (since, until, reason, is_exhausted) in sorted(self._refused.items())
                if is_exhausted == exhausted
            ]

    def active(self) -> List[Dict[str, str]]:
        """Workers in the ordinary refusal cooldown now, sorted by host; expired records are dropped."""
        return self._current(exhausted=False)

    def exhausted(self) -> List[Dict[str, str]]:
        """Workers out of selection until their account quota resets, sorted by host; expired records are dropped."""
        return self._current(exhausted=True)


# The router polls every worker's /limits in the background this often, so /health knows about a worker
# that is down even when no request arrives.
WORKER_POLL_INTERVAL_SECONDS = 60

# A worker is reported offline after this many failed polls in a row: one lost poll (a restart of the
# worker, a network blip) is not an outage. The first successful poll clears it.
WORKER_OFFLINE_AFTER_FAILED_POLLS = 3

# /health reports "degraded" when no poll cycle has completed for this long: a dead poller knows nothing.
POLLER_STALE_SECONDS = 5 * 60

# How much of a failed poll's error text the poller (and public /health) keeps.
POLL_REASON_MAX_CHARS = 200


class WorkerPoller:
    """Background poll of every worker, kept in memory for /health. It does not take part in selection:
    the request path polls the workers itself, because it needs quotas fresher than a minute."""

    def __init__(
        self,
        fetch: Callable[[], List[WorkerStatus]],
        total: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._fetch = fetch
        self.total = total
        self.clock = clock
        self.started_at = clock()
        self.last_poll: Optional[float] = None  # end of the last completed cycle
        self._failing: Dict[str, Tuple[int, float, str]] = {}  # worker name -> (failed polls in a row, first at, reason)
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def run_cycle(self) -> None:
        """Poll every worker once and update the record. An exception leaves the record as it was."""
        statuses = self._fetch()
        now = self.clock()
        went_offline: List[Tuple[str, str]] = []
        came_back: List[str] = []
        with self._lock:
            for ws in statuses:
                host = ws.target.name
                if ws.is_online:
                    previous = self._failing.pop(host, None)
                    if previous is not None and previous[0] >= WORKER_OFFLINE_AFTER_FAILED_POLLS:
                        came_back.append(host)
                    continue
                count, first_at, _ = self._failing.get(host, (0, now, ""))
                reason = (ws.error or f"HTTP {ws.status_code}")[:POLL_REASON_MAX_CHARS]
                self._failing[host] = (count + 1, first_at, reason)
                if count + 1 == WORKER_OFFLINE_AFTER_FAILED_POLLS:
                    went_offline.append((host, reason))
            self.last_poll = now
        for host, reason in went_offline:
            logger.warning(
                "Worker %s is offline: %d failed polls in a row (threshold %d): %s",
                host, WORKER_OFFLINE_AFTER_FAILED_POLLS, WORKER_OFFLINE_AFTER_FAILED_POLLS, reason
            )
        for host in came_back:
            logger.info("Worker %s is back online", host)

    def run_forever(self) -> None:
        while True:
            try:
                self.run_cycle()
            except Exception:
                logger.exception("Worker poll cycle failed")
            if self.stop_event.wait(WORKER_POLL_INTERVAL_SECONDS):
                return

    def start(self) -> None:
        self.thread = threading.Thread(target=self.run_forever, name="worker-poller", daemon=True)
        self.thread.start()

    def snapshot(self) -> Dict[str, Any]:
        """The /health view: offline workers (sorted by host), the last completed cycle, staleness."""
        now = self.clock()
        with self._lock:
            offline = [
                {"host": host, "since": _iso_utc(first_at), "reason": reason}
                for host, (count, first_at, reason) in sorted(self._failing.items())
                if count >= WORKER_OFFLINE_AFTER_FAILED_POLLS
            ]
            last_poll = self.last_poll
        reference = last_poll if last_poll is not None else self.started_at
        return {
            "workers_offline": offline,
            "workers_total": self.total,
            "last_poll": _iso_utc(last_poll) if last_poll is not None else None,
            "poller_stale": now - reference > POLLER_STALE_SECONDS,
        }


def create_router_blueprint(
    workers: List[WorkerTarget],
    default_model: str,
    fallback_config: Optional[FallbackConfig] = None,
    interleave: Optional[InterleaveConfig] = None,
    alert_send: Optional[Callable[[str], None]] = None,
) -> Blueprint:
    if not default_model or not isinstance(default_model, str) or not default_model.strip():
        raise ValueError("default_model is required and must be a non-empty string")

    clean_default_model = default_model.strip()
    bp = Blueprint("router", __name__, url_prefix="/router")
    load = WorkerLoad()
    bp.worker_load = load
    cooldown = RefusalCooldown()
    bp.refusal_cooldown = cooldown
    alerts = RouterAlerts(send=alert_send)
    bp.alerts = alerts
    # None = interleave mode off: the ordinary selection (fewest in flight, then highest 5h quota).
    rotation = InterleaveRotation(workers, interleave) if interleave is not None else None
    bp.interleave_rotation = rotation
    bp.slot_wait_seconds = SLOT_WAIT_SECONDS
    # /health tells from these whether any worker can take a call at all.
    bp.worker_hosts = [w.name for w in workers]

    def _try_fallback(
        prompt: str,
        fb_config: FallbackConfig,
        quota_group: str,
        model: str,
        statuses: List[WorkerStatus],
        json_schema: Optional[Dict[str, Any]] = None,
        worker_error: Optional[str] = None,
    ):
        """Attempt OpenAI-compatible fallback API call and return Flask response."""
        logger.info(
            "No worker available or the picked worker refused for group=%s, attempting fallback API (effort=%s)",
            quota_group, fb_config.reasoning_effort
        )
        try:
            result = call_openai_fallback(prompt, fb_config, json_schema=json_schema)
            flask_resp = jsonify(result)
            flask_resp.headers["X-Routed-Worker"] = "openai-fallback"
            flask_resp.headers["X-Routed-Model-Group"] = "fallback"
            return flask_resp
        except FallbackError as e:
            logger.error("Fallback API also failed: %s", e.message)
            error_response: Dict[str, Any] = {
                "error": "Worker and fallback failed" if worker_error else "No available worker and fallback failed",
                "fallback_error": e.message,
            }
            if worker_error:
                error_response["worker_error"] = worker_error
            else:
                error_response["workers_summary"] = [s.to_dict() for s in statuses]

            return jsonify(error_response), 502

    def _fetch_all_worker_statuses() -> List[WorkerStatus]:
        statuses: List[WorkerStatus] = []
        if not workers:
            return statuses

        max_workers = min(len(workers), 10)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(poll_worker_limits, w): w for w in workers}
            for fut in as_completed(futures):
                statuses.append(fut.result())
        return statuses

    # Not started here: the entrypoint starts it, so tests and tools that build the app make no network calls.
    bp.worker_poller = WorkerPoller(fetch=_fetch_all_worker_statuses, total=len(workers))

    @bp.route("/status", methods=["GET"])
    def router_status():
        statuses = _fetch_all_worker_statuses()
        online_count = sum(1 for s in statuses if s.is_online)
        return jsonify({
            "total_workers": len(workers),
            "online_workers": online_count,
            "default_model": clean_default_model,
            "fallback_configured": fallback_config is not None,
            "fallback_model": fallback_config.model if fallback_config else None,
            "fallback_reasoning_effort": fallback_config.reasoning_effort if fallback_config else None,
            "workers": [s.to_dict() for s in statuses]
        })

    @bp.route("/chat", methods=["POST"])
    def router_chat():
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400

        body: Dict[str, Any] = request.get_json(silent=True) or {}
        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Missing or empty 'prompt' field in JSON body"}), 400

        req_model = body.get("model")
        if req_model and isinstance(req_model, str) and req_model.strip():
            model = req_model.strip()
        else:
            model = clean_default_model

        # Ensure forwarded request body explicitly includes the resolved model
        body["model"] = model

        quota_group = get_model_quota_group(model)
        json_schema = body.get("json_schema")
        if json_schema is not None and not schema_is_strict_compatible(json_schema):
            return jsonify({"error": "'json_schema' must be strict: every object sets "
                                     "\"additionalProperties\": false and lists all its properties in \"required\""}), 400
        schema_validator: Optional[Draft202012Validator] = None
        if json_schema is not None:
            try:
                Draft202012Validator.check_schema(json_schema)
            except SchemaError as e:
                return jsonify({"error": f"'json_schema' is not a valid JSON Schema: {e.message[:200]}"}), 400
            bad_ref = unresolvable_ref(json_schema)
            if bad_ref is not None:
                return jsonify({"error": f"'json_schema' has a $ref that does not resolve inside it: {bad_ref[:200]}"}), 400
            schema_validator = Draft202012Validator(json_schema)
        timeout_raw = body.get("timeout", 300)
        try:
            timeout_val = int(timeout_raw)
        except (ValueError, TypeError):
            timeout_val = 300

        # 1. Concurrently poll all workers for fresh limits
        statuses = _fetch_all_worker_statuses()

        # 2. Filter and rank workers
        ranked = select_best_workers(statuses, quota_group)
        cooling = {c["host"]: c for c in cooldown.active()}
        exhausted = {c["host"]: c for c in cooldown.exhausted()}
        for ws, _ in ranked:
            if ws.target.name in cooling:
                c = cooling[ws.target.name]
                logger.info(
                    "Skipping worker %s: refused a call at %s, in cooldown until %s (%s)",
                    c["host"], c["since"], c["until"], c["reason"]
                )
            elif ws.target.name in exhausted:
                c = exhausted[ws.target.name]
                logger.info(
                    "Skipping worker %s: account quota exhausted at %s, out until the reset at %s",
                    c["host"], c["since"], c["until"]
                )
        cooling.update(exhausted)
        ranked = [item for item in ranked if item[0].target.name not in cooling]
        if not ranked:
            # No eligible workers — try fallback if configured
            if fallback_config:
                alerts.fallback_only(fallback_config.model, _workers_state(statuses, quota_group, cooling, exhausted))
                return _try_fallback(
                    prompt, fallback_config, quota_group, model,
                    statuses, json_schema=json_schema
                )

            return jsonify({
                "error": "No available workers with sufficient quota",
                "quota_group": quota_group,
                "model": model,
                "workers_summary": [s.to_dict() for s in statuses]
            }), 503

        # 3. Mode off: exactly one attempt, the picked worker. A refusal goes straight to the fallback (or 502),
        #    never to another worker: an attempt may last the whole timeout, and a chain of them cost clients minutes.
        #    Interleave mode: the turn's worker; after its refusal ONE retry on the next worker of the interleave
        #    order (the refused one excluded), then the fallback. Eligible workers that are all at their
        #    max_inflight are waited for (bp.slot_wait_seconds over the whole call) before the fallback.
        if rotation is None:
            worker_status, five_hour_rem = load.acquire(ranked)
            flask_resp, refusal = _attempt(worker_status, five_hour_rem, body, model, quota_group,
                                           timeout_val, schema_validator)
            if flask_resp is not None:
                return flask_resp
        else:
            refused: Tuple[str, ...] = ()
            refusal = None
            wait_until = time.monotonic() + bp.slot_wait_seconds
            for _ in range(INTERLEAVE_ATTEMPTS):
                picked = load.acquire_interleaved(ranked, rotation, exclude=refused, wait_until=wait_until)
                if picked is None:
                    break
                worker_status, five_hour_rem = picked
                flask_resp, refusal = _attempt(worker_status, five_hour_rem, body, model, quota_group,
                                               timeout_val, schema_validator)
                if flask_resp is not None:
                    return flask_resp
                refused += (worker_status.target.name,)
            if refusal is None:
                # Every eligible worker stayed at its max_inflight for the whole wait: as when no worker is available.
                if fallback_config:
                    return _try_fallback(
                        prompt, fallback_config, quota_group, model,
                        statuses, json_schema=json_schema
                    )
                return jsonify({
                    "error": "No available workers with sufficient quota",
                    "quota_group": quota_group,
                    "model": model,
                    "workers_summary": [s.to_dict() for s in statuses]
                }), 503

        if fallback_config:
            return _try_fallback(
                prompt, fallback_config, quota_group, model,
                statuses, json_schema=json_schema, worker_error=refusal
            )

        return jsonify({
            "error": "The worker failed to process the request",
            "worker_error": refusal,
        }), 502

    def _workers_state(
        statuses: List[WorkerStatus],
        quota_group: str,
        cooling: Dict[str, Dict[str, str]],
        exhausted: Dict[str, Dict[str, str]],
    ) -> str:
        """Why each worker could not take the call, one clause per worker, for the fallback alert."""
        parts = []
        for ws in sorted(statuses, key=lambda s: s.target.name):
            name = ws.target.name
            if name in exhausted:
                parts.append(f"{name}: account quota exhausted until {exhausted[name]['until']}")
            elif name in cooling:
                parts.append(f"{name}: refused a call, out until {cooling[name]['until']} "
                             f"({cooling[name]['reason'][:120]})")
            elif not ws.is_online:
                parts.append(f"{name}: offline")
            else:
                parts.append(f"{name}: no {quota_group} quota left")
        return "; ".join(parts) or "none configured"

    def _attempt(
        worker_status: WorkerStatus,
        five_hour_rem: float,
        body: Dict[str, Any],
        model: str,
        quota_group: str,
        timeout_val: int,
        schema_validator: Optional[Draft202012Validator],
    ) -> Tuple[Optional[Response], Optional[str]]:
        """One call to a worker already counted in flight: (the response to return, None) or (None, the refusal).
        A refusal puts the worker into cooldown or out until its quota reset, as the refusal says."""
        target = worker_status.target
        routed_group = BACKEND_CODEX if target.backend == BACKEND_CODEX else quota_group
        chat_url = target.chat_url
        logger.info(
            "Routing request (model=%s, group=%s) to %s (5h quota: %.1f%%)",
            model if target.backend != BACKEND_CODEX else "the node's codex.model", routed_group, target.name,
            five_hour_rem * 100
        )

        # Why the worker goes into cooldown (None = it does not).
        cooldown_reason: Optional[str] = None
        # (seconds until the account quota resets, whether the refusal named it) when the refusal says so.
        exhaustion: Optional[Tuple[int, bool]] = None
        try:
            resp = requests.post(
                chat_url,
                auth=(target.user, target.password),
                json=body,
                timeout=timeout_val,
                headers={"User-Agent": "llm-router/1.0"}
            )

            # A server error (500, 502, 503, 504) or quota exhaustion (429) is a refusal of the worker.
            if resp.status_code >= 500 or resp.status_code == 429:
                refusal = (
                    f"Worker {target.name} returned HTTP {resp.status_code}: "
                    f"{resp.text[:150]}"
                )
                rejection_text = worker_error_text(resp.text)
                cooldown_reason = f"HTTP {resp.status_code}: {rejection_text[:REFUSAL_REASON_MAX_CHARS]}"
                exhaustion = quota_exhaustion(resp.text)
                rejected_model = model_not_recognized(rejection_text)
                if rejected_model is not None:
                    alerts.model_rejected(target.name, rejected_model or model, rejection_text)
            else:
                refusal = None
                if 200 <= resp.status_code < 300:
                    # The worker ran the call: whatever the answer is worth, it is not blocked.
                    cooldown.clear(target.name)
                    alerts.worker_answered(target.name)
                response_data = resp.content
                if schema_validator is not None and 200 <= resp.status_code < 300:
                    worker_status_word, reason = structured_output_refusal(response_data, schema_validator)
                    if reason is not None:
                        refusal = (
                            f"Worker {target.name} answered HTTP {resp.status_code} "
                            f"(status {worker_status_word!r}) without a usable answer: {reason}"
                        )

                if refusal is None:
                    # Return the response if successful or a client error (e.g. 400 Bad Request)
                    flask_resp = Response(
                        response_data,
                        status=resp.status_code,
                        mimetype=resp.headers.get("Content-Type", "application/json")
                    )
                    flask_resp.headers["X-Routed-Worker"] = target.name
                    flask_resp.headers["X-Routed-Model-Group"] = routed_group
                    flask_resp.headers["X-Routed-5h-Remaining"] = f"{five_hour_rem:.4f}"
                    return flask_resp, None

        except requests.exceptions.RequestException as e:
            refusal = f"Worker {target.name} network error: {e}"
            # A read timeout depends on the request (its own `timeout`, a long prompt), not on the worker's
            # health, so it starts no cooldown; a failure to connect does.
            if not isinstance(e, requests.exceptions.ReadTimeout):
                cooldown_reason = f"network error: {str(e)[:REFUSAL_REASON_MAX_CHARS]}"
        finally:
            load.release(target.name)

        logger.warning(refusal)
        if cooldown_reason is not None and exhaustion is not None:
            seconds, named = exhaustion
            until = cooldown.record_exhausted(target.name, cooldown_reason, seconds)
            if named:
                logger.warning(
                    "Worker %s account quota is exhausted: out of selection for %d s, until %s: %s",
                    target.name, seconds, _iso_utc(until), cooldown_reason
                )
            else:
                logger.warning(
                    "Worker %s account quota is exhausted, the refusal names no reset time: out of selection "
                    "for the default %d s, until %s: %s",
                    target.name, seconds, _iso_utc(until), cooldown_reason
                )
        elif cooldown_reason is not None:
            cooldown.record(target.name, cooldown_reason)
            logger.warning(
                "Worker %s is in cooldown for %d s: %s",
                target.name, REFUSAL_COOLDOWN_SECONDS, cooldown_reason
            )
        return None, refusal

    return bp
