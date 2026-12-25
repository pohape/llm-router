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
from config import BACKEND_CLAUDE, BACKEND_CODEX, SWITCHED_OFF_FIELD, WorkerTarget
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
    # An agy worker: its `claude_gpt` group. A Claude worker: its own quota (its /claude/limits group `claude`).
    claude_weekly: float = 0.0
    claude_5h: float = 0.0
    raw_limits: Optional[Dict[str, Any]] = None
    # A Codex worker's own quota (its /codex/limits group `codex`); agy workers leave them at 0.
    codex_weekly: float = 0.0
    codex_5h: float = 0.0

    def quota(self, quota_group: str) -> Tuple[float, float]:
        """(weekly remaining, 5h remaining) that decide this worker's eligibility for a call of `quota_group`.
        A Codex or Claude worker answers every call with its configured model, so its own quota decides."""
        if self.target.backend == BACKEND_CODEX:
            return self.codex_weekly, self.codex_5h
        if self.target.backend == BACKEND_CLAUDE:
            return self.claude_weekly, self.claude_5h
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
        if self.target.backend == BACKEND_CLAUDE:
            return {
                "host": self.target.name,
                "backend": BACKEND_CLAUDE,
                "online": self.is_online,
                "status_code": self.status_code,
                "error": self.error,
                "quotas": {
                    "claude": {
                        "weekly_remaining": self.claude_weekly,
                        "five_hour_remaining": self.claude_5h,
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
        if worker.backend == BACKEND_CLAUDE:
            claude_cli_info = groups.get("claude", {})
            return WorkerStatus(
                target=worker,
                is_online=True,
                status_code=200,
                claude_weekly=float(claude_cli_info.get("weekly_remaining", 0.0)),
                claude_5h=float(claude_cli_info.get("five_hour_remaining", 0.0)),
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


# A worker with this much or less of a window left (weekly or 5h) takes no call.
QUOTA_EXHAUSTED_BELOW = 0.001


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
        if weekly <= QUOTA_EXHAUSTED_BELOW:
            logger.info(
                "Skipping worker %s: weekly quota exhausted (%.2f%%)",
                ws.target.name, weekly * 100
            )
            continue

        # A worker with no 5h quota refuses the call with 429 (agy "Individual quota reached") and the
        # request goes to the paid fallback, though another worker still has quota: skip it.
        if five_hour <= QUOTA_EXHAUSTED_BELOW:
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
        self._lock = threading.Lock()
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

    def acquire_rotated(
        self,
        ranked: List[Tuple[WorkerStatus, float]],
        rotation: "WorkerRotation",
        exclude: Tuple[str, ...] = (),
    ) -> Optional[Tuple[WorkerStatus, float]]:
        """Rotation mode: the next worker of `rotation` among `ranked` (minus `exclude`), counted as in flight;
        None when no candidate is left. The pointer advances under the same lock as the in-flight count, so
        concurrent calls never take the same turn. Nothing is capped and nobody waits: the in-flight count is
        kept for the ordinary selection and for whoever reads `inflight`."""
        by_name = {item[0].target.name: item for item in ranked if item[0].target.name not in exclude}
        with self._lock:
            name = rotation.next_worker(by_name.__contains__)
            if name is None:
                return None
            self.inflight[name] = self.inflight.get(name, 0) + 1
            return by_name[name]

    def set_ring(self, rotation: "WorkerRotation", names: List[str]) -> None:
        """A config reload changed the ring's members: under the lock of a turn, so no call sees half the change."""
        with self._lock:
            rotation.set_workers(names)


class WorkerRotation:
    """Rotation mode: ONE ring over all workers of every backend (agy, claude, codex) in config order, the
    hybrid node's own targets first; in memory only (a restart starts again from the first worker).

    A call takes the first worker, starting at the ring's pointer, that can take it (`free`: online, quota left,
    not in cooldown, not out until a quota reset); the pointer then moves just past it. A worker that cannot
    take the call is skipped without losing its place: when it is back, the pointer reaches it on its next pass,
    so it gets no burst of catch-up calls. The paid fallback is not in the ring. Not thread-safe by itself:
    WorkerLoad calls it under its lock.

    A config reload may change the members (a worker switched off or on, added or removed), see `set_workers`."""

    def __init__(self, workers: List[WorkerTarget]) -> None:
        self.names: List[str] = [w.name for w in workers]
        self.pointer = 0

    def next_worker(self, free: Callable[[str], bool]) -> Optional[str]:
        for step in range(len(self.names)):
            index = (self.pointer + step) % len(self.names)
            if free(self.names[index]):
                self.pointer = (index + 1) % len(self.names)
                return self.names[index]
        return None

    def set_workers(self, names: List[str]) -> None:
        """New members, in config order. The pointer stays on the worker whose turn was next; if that worker left
        the ring, on the first one after it, in the old order, that is still a member. So nobody who stays is
        skipped or served twice, and a worker that joins waits for the pointer to reach its place in config order."""
        in_turn_order = [self.names[(self.pointer + step) % len(self.names)] for step in range(len(self.names))]
        self.names = list(names)
        self.pointer = next((self.names.index(name) for name in in_turn_order if name in self.names), 0)


# Rotation mode: worker attempts per call, the ring's next worker plus one retry on the one after it.
ROTATION_ATTEMPTS = 2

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


def worker_switched_off(body: str) -> bool:
    """Whether a worker's HTTP 503 body says its backend is switched off by its node's config (worker.py).

    The node took the switch between this router's limits poll and its call (on a hybrid node: the reload came
    while the call was on its way to the node's own backend). The worker is not at fault and the call has not
    run: no cooldown, and the call picks another worker without spending an attempt."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        return False
    return isinstance(data, dict) and data.get(SWITCHED_OFF_FIELD) is True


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


# A Claude worker's limits are learned only from its own runs (claude_limits.py), and an exhausted worker gets no
# run: a limit reset before its recorded time (23.12.2026: the account owner reset the weekly window by hand, the
# router kept skipping the worker for over an hour) would go unseen until that time. So while such a worker is out
# for its quota (a window at 0 remaining, or "out until the reset" after a refusal), one ordinary request per this
# interval is sent to it first, as a probe. Answered: the worker's tracker has fresh numbers and the worker is back.
# Refused: the request goes on as if the worker had not been tried, and no record of the worker changes.
RESET_PROBE_INTERVAL_SECONDS = 30 * 60

# Backends probed. Codex polls its usage (codex_limits.py) and agy's refusal names the reset of a quota nobody can
# reset by hand; a refusal of theirs is recorded "out until the reset" by the router all the same.
RESET_PROBE_BACKENDS = (BACKEND_CLAUDE,)

# Any other backend recorded "out until the reset" by a refusal is probed too, at this longer interval, but only while
# its own /limits reports quota left: the named reset may be far off while the account already has quota (23.12.2026:
# llm93 refused "Individual quota reached ... Resets in 145h" and was out for six days while its /limits showed
# 100 %/100 %). A worker whose /limits agrees it is exhausted is not probed.
STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS = 60 * 60


class ResetProbe:
    """When each exhausted worker may next be probed; in memory, per router process.

    The interval runs from the moment the router first sees the worker exhausted (the refusal that taught it has
    just happened: an immediate probe would only repeat it), then from each probe."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self.clock = clock
        # worker name -> when it was first seen exhausted, or last probed
        self._last: Dict[str, float] = {}

    def due(self, host: str, interval: float = RESET_PROBE_INTERVAL_SECONDS) -> bool:
        """Whether this request is the probe of `host`: True once per `interval`, to one caller."""
        with self._lock:
            now = self.clock()
            last = self._last.get(host)
            if last is not None and now - last < interval:
                return False
            self._last[host] = now
            return last is not None

    def forget(self, host: str) -> None:
        """The worker is not exhausted: its next exhaustion starts a new interval."""
        with self._lock:
            self._last.pop(host, None)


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
        # Called at the start of every cycle (the app sets the config reload check): a worker switched off in
        # config.yaml is not polled even when no request arrives.
        self.before_cycle: Optional[Callable[[], None]] = None

    def keep_only(self, hosts: List[str]) -> None:
        """A config reload changed the workers: the record keeps only the ones still routed to."""
        with self._lock:
            self.total = len(hosts)
            self._failing = {host: record for host, record in self._failing.items() if host in hosts}

    def run_cycle(self) -> None:
        """Poll every worker once and update the record. An exception leaves the record as it was."""
        if self.before_cycle is not None:
            self.before_cycle()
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


@dataclass(frozen=True)
class RouterConfig:
    """What a routing decision reads from config.yaml. A reload replaces the whole object, so a call that began on
    one configuration ends on it."""
    # The workers that are switched on, in config order: the ring's members.
    workers: List[WorkerTarget]
    default_model: str
    # None = no paid API: none configured, or switched off (`fallback.enabled: false`).
    fallback: Optional[FallbackConfig]
    rotation: bool


def create_router_blueprint(
    workers: List[WorkerTarget],
    default_model: str,
    fallback_config: Optional[FallbackConfig] = None,
    rotation: bool = False,
    alert_send: Optional[Callable[[str], None]] = None,
) -> Blueprint:
    bp = Blueprint("router", __name__, url_prefix="/router")
    load = WorkerLoad()
    bp.worker_load = load
    cooldown = RefusalCooldown()
    bp.refusal_cooldown = cooldown
    reset_probe = ResetProbe()
    bp.reset_probe = reset_probe
    alerts = RouterAlerts()
    bp.alerts = alerts
    # Lives as long as the process, whatever the mode: its pointer survives every change of its members.
    ring = WorkerRotation(workers)

    def apply_config(
        workers: List[WorkerTarget],
        default_model: str,
        fallback_config: Optional[FallbackConfig] = None,
        rotation: bool = False,
        alert_send: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Put a configuration in force for the next routing decision: at creation and on every reload of
        config.yaml. What the router knows about a worker (cooldown, quota exhaustion, alerts) is keyed by its
        name and is not touched: a worker switched off and on again is still out until its reset."""
        if not default_model or not isinstance(default_model, str) or not default_model.strip():
            raise ValueError("default_model is required and must be a non-empty string")
        names = [w.name for w in workers]
        load.set_ring(ring, names)
        bp.live = RouterConfig(list(workers), default_model.strip(), fallback_config, rotation)
        # None = rotation mode off: the ordinary selection (fewest in flight, then highest 5h quota).
        bp.rotation = ring if rotation else None
        # /health tells from these whether any worker can take a call at all.
        bp.worker_hosts = names
        bp.worker_poller.keep_only(names)
        alerts.send = alert_send

    bp.apply_config = apply_config

    def _try_fallback(
        prompt: str,
        fb_config: FallbackConfig,
        quota_group: str,
        model: str,
        statuses: List[WorkerStatus],
        json_schema: Optional[Dict[str, Any]] = None,
        worker_error: Optional[str] = None,
        prompt_cache_key: Optional[str] = None,
    ):
        """Attempt OpenAI-compatible fallback API call and return Flask response."""
        logger.info(
            "No worker available or the picked worker refused for group=%s, attempting fallback API (effort=%s)",
            quota_group, fb_config.reasoning_effort
        )
        try:
            result = call_openai_fallback(prompt, fb_config, json_schema=json_schema,
                                          prompt_cache_key=prompt_cache_key)
            flask_resp = jsonify(result)
            flask_resp.headers["X-Routed-Worker"] = "openai-fallback"
            flask_resp.headers["X-Routed-Model-Group"] = "fallback"
            return flask_resp
        except FallbackError as e:
            logger.error("Fallback API also failed: %s", e.message)
            if e.no_credits:
                alerts.fallback_no_credits(fb_config.model, e.message)
            error_response: Dict[str, Any] = {
                "error": "Worker and fallback failed" if worker_error else "No available worker and fallback failed",
                "fallback_error": e.message,
            }
            if worker_error:
                error_response["worker_error"] = worker_error
            else:
                error_response["workers_summary"] = [s.to_dict() for s in statuses]

            return jsonify(error_response), 502

    def _fetch_all_worker_statuses(workers: Optional[List[WorkerTarget]] = None) -> List[WorkerStatus]:
        """Poll `workers`; the background poll passes none and gets the ones in force now."""
        statuses: List[WorkerStatus] = []
        if workers is None:
            workers = bp.live.workers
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
    apply_config(workers, default_model, fallback_config, rotation, alert_send)

    @bp.route("/status", methods=["GET"])
    def router_status():
        live = bp.live
        fallback_config = live.fallback
        statuses = _fetch_all_worker_statuses(live.workers)
        online_count = sum(1 for s in statuses if s.is_online)
        return jsonify({
            **({"mode": "rotation"} if live.rotation else {}),
            "total_workers": len(live.workers),
            "online_workers": online_count,
            "default_model": live.default_model,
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

        # Optional: used only by the paid fallback (OpenAI `prompt_cache_key`); workers ignore it.
        prompt_cache_key = body.get("prompt_cache_key")
        if prompt_cache_key is not None and (not isinstance(prompt_cache_key, str) or not prompt_cache_key.strip()):
            return jsonify({"error": "'prompt_cache_key' must be a non-empty string"}), 400

        # The configuration of this call, to its end: a reload of config.yaml counts from the next call.
        live = bp.live
        fallback_config = live.fallback

        req_model = body.get("model")
        if req_model and isinstance(req_model, str) and req_model.strip():
            model = req_model.strip()
        else:
            model = live.default_model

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
        statuses = _fetch_all_worker_statuses(live.workers)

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
        # At most one worker out for its quota is probed by this request (RESET_PROBE_INTERVAL_SECONDS).
        probe: Optional[WorkerStatus] = None
        for ws in statuses:
            name = ws.target.name
            if not ws.is_online or name in cooling:
                continue
            quota_left = min(ws.quota(quota_group)) > QUOTA_EXHAUSTED_BELOW
            if name not in exhausted and quota_left:
                reset_probe.forget(name)
            elif ws.target.backend in RESET_PROBE_BACKENDS:
                if probe is None and reset_probe.due(name):
                    probe = ws
            elif name in exhausted and quota_left:
                if probe is None and reset_probe.due(name, STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS):
                    probe = ws
        cooling.update(exhausted)
        ranked = [item for item in ranked if item[0].target.name not in cooling]
        if probe is not None:
            five_hour_rem = probe.quota(quota_group)[1]
            load.acquire([(probe, five_hour_rem)])
            flask_resp, _, _ = _attempt(probe, five_hour_rem, body, model, quota_group, timeout_val,
                                        schema_validator, is_probe=True)
            if flask_resp is not None:
                return flask_resp
        if not ranked:
            # No eligible workers — try fallback if configured
            if fallback_config:
                alerts.fallback_only(fallback_config.model, _workers_state(statuses, quota_group, cooling, exhausted))
                return _try_fallback(
                    prompt, fallback_config, quota_group, model,
                    statuses, json_schema=json_schema, prompt_cache_key=prompt_cache_key
                )

            return jsonify({
                "error": "No available workers with sufficient quota",
                "quota_group": quota_group,
                "model": model,
                "workers_summary": [s.to_dict() for s in statuses]
            }), 503

        # 3. Mode off: exactly one attempt, the picked worker. A refusal goes straight to the fallback (or 502),
        #    never to another worker: an attempt may last the whole timeout, and a chain of them cost clients minutes.
        #    Rotation mode: the ring's next worker; after its refusal ONE retry on the worker after it (the
        #    refused one excluded), then the fallback. `ranked` is not empty here, so the first attempt always runs.
        #    Either mode: a worker that answers "switched off by config" has left since it was polled; the call
        #    picks again without it and the attempt is not spent.
        attempts = ROTATION_ATTEMPTS if live.rotation else 1
        refused: Tuple[str, ...] = ()
        refusal = None
        while attempts and ranked:
            if live.rotation:
                picked = load.acquire_rotated(ranked, ring, exclude=refused)
                if picked is None:
                    break
            else:
                picked = load.acquire(ranked)
            worker_status, five_hour_rem = picked
            flask_resp, refusal, switched_off = _attempt(worker_status, five_hour_rem, body, model, quota_group,
                                                         timeout_val, schema_validator)
            if flask_resp is not None:
                return flask_resp
            if switched_off:
                ranked = [item for item in ranked if item[0] is not worker_status]
                continue
            attempts -= 1
            refused += (worker_status.target.name,)

        if fallback_config:
            return _try_fallback(
                prompt, fallback_config, quota_group, model,
                statuses, json_schema=json_schema, worker_error=refusal,
                prompt_cache_key=prompt_cache_key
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
        return "; ".join(parts) or "none switched on"

    def _attempt(
        worker_status: WorkerStatus,
        five_hour_rem: float,
        body: Dict[str, Any],
        model: str,
        quota_group: str,
        timeout_val: int,
        schema_validator: Optional[Draft202012Validator],
        is_probe: bool = False,
    ) -> Tuple[Optional[Response], Optional[str], bool]:
        """One call to a worker already counted in flight: (the response to return, None, False) or (None, the
        refusal, whether the worker only said it is switched off by its node's config).
        A refusal puts the worker into cooldown or out until its quota reset, as the refusal says; a switched-off
        answer does neither.
        `is_probe`: the call is a reset probe of a worker that is out for its quota. Its refusal changes no record
        (the worker stays out exactly as it was); its 2xx answer clears the record like any other."""
        target = worker_status.target
        own_model = target.backend in (BACKEND_CODEX, BACKEND_CLAUDE)
        routed_group = target.backend if own_model else quota_group
        chat_url = target.chat_url
        logger.info(
            "Routing request (model=%s, group=%s) to %s (5h quota: %.1f%%)%s",
            f"the node's {target.backend}.model" if own_model else model, routed_group, target.name,
            five_hour_rem * 100,
            f": a probe for an early quota reset, one per {RESET_PROBE_INTERVAL_SECONDS} s while it is out"
            if is_probe else ""
        )

        # Why the worker goes into cooldown (None = it does not).
        cooldown_reason: Optional[str] = None
        # (seconds until the account quota resets, whether the refusal named it) when the refusal says so.
        exhaustion: Optional[Tuple[int, bool]] = None
        switched_off = False
        # The worker ran the call (HTTP 2xx), whatever the answer is worth.
        answered = False
        try:
            resp = requests.post(
                chat_url,
                auth=(target.user, target.password),
                json=body,
                timeout=timeout_val,
                headers={"User-Agent": "llm-router/1.0"}
            )

            # A server error (500, 502, 503, 504) or quota exhaustion (429) is a refusal of the worker.
            if resp.status_code == 503 and worker_switched_off(resp.text):
                refusal = f"Worker {target.name} is switched off by its node's config"
                switched_off = True
            elif resp.status_code >= 500 or resp.status_code == 429:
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
                    answered = True
                    cooldown.clear(target.name)
                    alerts.worker_answered(target.name)
                    if is_probe:
                        logger.info("Worker %s answered the probe: its quota was reset early, it is back in "
                                    "selection", target.name)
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
                    return flask_resp, None, False

        except requests.exceptions.RequestException as e:
            refusal = f"Worker {target.name} network error: {e}"
            # A read timeout depends on the request (its own `timeout`, a long prompt), not on the worker's
            # health, so it starts no cooldown; a failure to connect does.
            if not isinstance(e, requests.exceptions.ReadTimeout):
                cooldown_reason = f"network error: {str(e)[:REFUSAL_REASON_MAX_CHARS]}"
        finally:
            load.release(target.name)

        if switched_off:
            logger.info("%s: the call picks another worker", refusal)
            return None, refusal, True
        if is_probe and not answered:
            logger.info("Worker %s refused the probe and stays out as before: %s", target.name, refusal)
            return None, refusal, False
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
        return None, refusal, False

    return bp
