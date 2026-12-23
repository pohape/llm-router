"""Background tracking of the Codex (ChatGPT subscription) usage limits, the analogue of `agy -p /usage`.

`codex exec --json` carries no rate-limit snapshot in its event stream (checked with codex-cli 0.172.0: only
thread/turn/item events and usage tokens). The CLI's app-server, however, answers the JSON-RPC request
`account/rateLimits/read`, which reads the account's usage from the backend WITHOUT a model call, so it costs no
quota. The tracker starts `codex app-server` (stdio transport), sends `initialize`, `initialized` and that request,
reads the answer and stops the process. Answer (fields used here):

  {"rateLimits": {"primary":   {"usedPercent": 0,  "windowDurationMins": 300,   "resetsAt": 1796511293},
                  "secondary": {"usedPercent": 67, "windowDurationMins": 10080, "resetsAt": 1796908395},
                  "rateLimitReachedType": null, "planType": "plus"},
   "ordinaryUsageAllowed": true}
"""

from datetime import datetime, timezone
import json
import logging
import os
import selectors
import subprocess
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("llm-router.codex-limits")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CODEX_LIMITS_FILE = os.path.join(DATA_DIR, "codex_limits.json")

# One usage read: app-server start plus one backend request (about 11 s measured).
CODEX_USAGE_TIMEOUT_SECONDS = 45

# A window this long or shorter is the 5-hour window; longer ones are weekly.
FIVE_HOUR_WINDOW_MAX_MINUTES = 6 * 60


def _iso(ts: Optional[int]) -> Optional[str]:
    if not isinstance(ts, (int, float)):
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_codex_rate_limits(result: Dict[str, Any]) -> Dict[str, Any]:
    """The `codex` quota group, in the agy limits' keys (remaining fractions 0..1, reset times ISO UTC).

    Remaining is 1 - usedPercent/100 per window. A snapshot that says the limit is reached
    (`rateLimitReachedType` set, or `ordinaryUsageAllowed` false) has 0 five-hour remaining whatever the
    percentages say, so the router skips the node. A missing window counts as fully used: no data, no calls."""
    snapshot = result.get("rateLimits") if isinstance(result, dict) else None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    group: Dict[str, Any] = {
        "name": "Codex",
        "weekly_remaining": 0.0,
        "weekly_reset": None,
        "weekly_reset_ts": None,
        "five_hour_remaining": 0.0,
        "five_hour_reset": None,
        "five_hour_reset_ts": None,
        "limit_reached": False,
    }
    for key in ("primary", "secondary"):
        window = snapshot.get(key)
        if not isinstance(window, dict):
            continue
        used = window.get("usedPercent")
        minutes = window.get("windowDurationMins")
        if not isinstance(used, (int, float)):
            continue
        remaining = max(0.0, min(1.0, 1.0 - float(used) / 100.0))
        if isinstance(minutes, (int, float)):
            is_five_hour = minutes <= FIVE_HOUR_WINDOW_MAX_MINUTES
        else:
            is_five_hour = key == "primary"
        prefix = "five_hour" if is_five_hour else "weekly"
        group[f"{prefix}_remaining"] = remaining
        group[f"{prefix}_reset_ts"] = window.get("resetsAt")
        group[f"{prefix}_reset"] = _iso(window.get("resetsAt"))
    if snapshot.get("rateLimitReachedType") or result.get("ordinaryUsageAllowed") is False:
        group["limit_reached"] = True
        group["five_hour_remaining"] = 0.0
    group["plan_type"] = snapshot.get("planType")
    return group


def seconds_until_reset(group: Optional[Dict[str, Any]], now: Optional[float] = None) -> Optional[int]:
    """Seconds until the exhausted Codex window resets (the latest reset of the windows at 0 remaining,
    else the 5-hour reset when the limit is flagged reached), None when unknown."""
    if not group:
        return None
    now = time.time() if now is None else now
    resets = [
        group.get(f"{prefix}_reset_ts")
        for prefix in ("five_hour", "weekly")
        if group.get(f"{prefix}_remaining", 1.0) <= 0.001
    ]
    resets = [r for r in resets if isinstance(r, (int, float)) and r > now]
    if not resets:
        return None
    return int(max(resets) - now)


def read_codex_rate_limits(codex_binary: str, timeout: float = CODEX_USAGE_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """One `account/rateLimits/read` through a short-lived `codex app-server`. Raises RuntimeError on failure."""
    proc = subprocess.Popen(
        [codex_binary, "app-server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        requests_ = [
            {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "llm-router", "version": "1"}}},
            {"method": "initialized"},
            {"id": 2, "method": "account/rateLimits/read", "params": {"excludeResetCreditDetails": True}},
        ]
        for message in requests_:
            proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RuntimeError(f"codex app-server gave no rate limits within {timeout:.0f} s")
            if not selector.select(timeout=left):
                continue
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"codex app-server exited (code {proc.poll()}) before answering")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict) or message.get("id") != 2:
                continue
            if "error" in message:
                raise RuntimeError(f"account/rateLimits/read failed: {str(message['error'])[:200]}")
            result = message.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("account/rateLimits/read returned no result object")
            return result
    finally:
        proc.kill()
        proc.wait(timeout=5)


class CodexLimitsTracker:
    """Periodic Codex usage read with a thread-safe in-memory cache, persisted to data/codex_limits.json.

    Serves the same payload shape as LimitsTracker: {"updated_at", "updated_at_iso", "groups": {"codex": {...}}}.
    The raw backend answer is not kept: it carries the account id."""

    def __init__(self, codex_binary: str, interval_seconds: int = 60, storage_path: str = CODEX_LIMITS_FILE):
        self.codex_binary = codex_binary
        self.interval = interval_seconds
        self.storage_path = storage_path
        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._cached_data: Optional[Dict[str, Any]] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                with self._lock:
                    self._cached_data = data
            except Exception as e:
                logger.warning("Could not read cached codex limits file: %s", e)

    def _save_to_disk(self, data: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            temp_path = f"{self.storage_path}.tmp.{os.getpid()}"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.storage_path)
        except Exception as e:
            logger.error("Failed to write codex limits to %s: %s", self.storage_path, e)

    def fetch_current_limits(self) -> Optional[Dict[str, Any]]:
        """Read the usage now and update the cache; on failure keep the previous cache."""
        with self._fetch_lock:
            try:
                result = read_codex_rate_limits(self.codex_binary)
            except Exception as e:
                logger.warning("codex usage read failed: %s", e)
                return self.get_limits()
            group = parse_codex_rate_limits(result)
            now = datetime.now(timezone.utc)
            payload = {
                "updated_at": int(now.timestamp()),
                "updated_at_iso": now.isoformat(),
                "groups": {"codex": group},
            }
            with self._lock:
                self._cached_data = payload
            self._save_to_disk(payload)
            logger.info("Updated codex limits: 5h=%.0f%% wk=%.0f%% reached=%s",
                        group["five_hour_remaining"] * 100, group["weekly_remaining"] * 100, group["limit_reached"])
            return payload

    def get_limits(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._cached_data

    def codex_group(self) -> Optional[Dict[str, Any]]:
        data = self.get_limits()
        groups = data.get("groups") if isinstance(data, dict) else None
        return groups.get("codex") if isinstance(groups, dict) else None

    def start(self) -> None:
        if self._thread and self._thread.is_alive() and not self._stop_event.is_set():
            return

        # Each thread has its own stop event, as in LimitsTracker.start: a start that comes before a stopped
        # thread has ended (the backend switched off and on again) is not lost.
        stop_event = self._stop_event = threading.Event()

        def _loop():
            self.fetch_current_limits()
            while not stop_event.wait(timeout=self.interval):
                self.fetch_current_limits()

        self._thread = threading.Thread(target=_loop, name="CodexLimitsTrackerThread", daemon=True)
        self._thread.start()
        logger.info("Codex limits tracking thread started (interval: %ds)", self.interval)

    def stop(self, wait: bool = True) -> None:
        """Stop the thread; the cached limits stay. `wait=False` does not wait for it (a config reload on the
        request path): it ends after the read it may be in."""
        self._stop_event.set()
        if self._thread and wait:
            self._thread.join(timeout=3)
        logger.info("Codex limits tracking thread stopped")
