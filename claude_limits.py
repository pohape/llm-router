"""Tracking of the Claude Code (claude.ai subscription) usage limits, the analogue of codex_limits.py.

There is NO background polling: the `claude` CLI has no usage query that costs no quota. The numbers come only from
the rate-limit event every `claude -p --output-format stream-json` run prints (the last one of the run counts):

  {"type":"rate_limit_event","rate_limit_info":{"status":"allowed_warning","resetsAt":1798128000,
   "rateLimitType":"seven_day","utilization":0.88,
   "unifiedWindows":{"five_hour":{"utilization":0.11,"resetsAt":1798000200,"status":"allowed"},
                     "seven_day":{"utilization":0.88,"resetsAt":1798128000,"status":"allowed_warning"}}}}

`status` values seen: `allowed`, `allowed_warning`; a refused call is expected to carry `rejected`. `resetsAt` is UNIX
seconds. `unifiedWindows` may lack a window: the top-level `rateLimitType` / `utilization` / `resetsAt` / `status`
describe the one window they name.
"""

from datetime import datetime, timezone
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger("llm-router.claude-limits")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLAUDE_LIMITS_FILE = os.path.join(DATA_DIR, "claude_limits.json")

STATUS_REJECTED = "rejected"

# The CLI's window name -> (the limits group's key prefix, the window's length in seconds). The length is used only
# for a window recorded without `resetsAt`: it counts as reset once its own length has passed since the record, so a
# full window with no reset time cannot keep the node out for ever (no run, no new numbers).
CLAUDE_WINDOWS: Dict[str, Tuple[str, int]] = {
    "seven_day": ("weekly", 7 * 24 * 3600),
    "five_hour": ("five_hour", 5 * 3600),
}


def _iso(ts: Optional[float]) -> Optional[str]:
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def parse_claude_rate_limit(info: Any) -> Dict[str, Dict[str, Any]]:
    """The windows one `rate_limit_info` describes: {"five_hour" | "seven_day": {"utilization", "resets_at",
    "status"}}. A window comes from `unifiedWindows`; the top-level fields fill what the window they name lacks,
    and a top-level `rejected` marks that window rejected. Windows without a utilization number are left out."""
    if not isinstance(info, dict):
        return {}
    unified = info.get("unifiedWindows")
    unified = unified if isinstance(unified, dict) else {}
    windows: Dict[str, Dict[str, Any]] = {}
    for key in CLAUDE_WINDOWS:
        raw = unified.get(key)
        raw = dict(raw) if isinstance(raw, dict) else {}
        if info.get("rateLimitType") == key:
            for field in ("utilization", "resetsAt", "status"):
                if raw.get(field) is None:
                    raw[field] = info.get(field)
            if info.get("status") == STATUS_REJECTED:
                raw["status"] = STATUS_REJECTED
        utilization = _number(raw.get("utilization"))
        if utilization is None:
            continue
        status = raw.get("status")
        windows[key] = {
            "utilization": utilization,
            "resets_at": _number(raw.get("resetsAt")),
            "status": status if isinstance(status, str) else None,
        }
    return windows


def usage_limit_reset(info: Any, failed: bool) -> Tuple[bool, Optional[float]]:
    """(whether the event says the usage limit is reached, the UNIX time that limit resets or None).

    Reached: a window (or the event itself) has status `rejected`; or the run failed and a window's utilization is
    1 or more. The reset is the latest `resetsAt` of the windows that say so."""
    if not isinstance(info, dict):
        return False, None
    reached = False
    resets = []
    for window in parse_claude_rate_limit(info).values():
        if window["status"] == STATUS_REJECTED or (failed and window["utilization"] >= 1.0):
            reached = True
            resets.append(window["resets_at"])
    if info.get("status") == STATUS_REJECTED:
        # A rejected window the tracker does not follow (another rateLimitType) still refuses the call.
        reached = True
        resets.append(_number(info.get("resetsAt")))
    resets = [r for r in resets if r is not None]
    return reached, (max(resets) if resets else None)


def claude_group(windows: Dict[str, Dict[str, Any]], now: float) -> Dict[str, Any]:
    """The `claude` quota group of /claude/limits from the recorded windows.

    remaining = max(0, 1 - utilization) per window. A window whose reset time is in the past has reset: utilization
    0 until the next run says otherwise. A `rejected` window has 0 remaining until its reset. A window never seen
    counts as unused; no window ever seen gives `known: false`."""
    group: Dict[str, Any] = {"name": "Claude", "limit_reached": False, "known": bool(windows)}
    for key, (prefix, length) in CLAUDE_WINDOWS.items():
        window = windows.get(key) or {}
        utilization, reset_ts, rejected = 0.0, None, False
        if window:
            resets_at = window.get("resets_at")
            expires = resets_at if resets_at is not None else window.get("recorded_at", now) + length
            if expires > now:
                utilization = float(window.get("utilization", 0.0))
                reset_ts = resets_at
                rejected = window.get("status") == STATUS_REJECTED
        if rejected:
            group["limit_reached"] = True
        group[f"{prefix}_remaining"] = 0.0 if rejected else round(max(0.0, 1.0 - utilization), 6)
        group[f"{prefix}_utilization"] = utilization
        group[f"{prefix}_reset"] = _iso(reset_ts)
        group[f"{prefix}_reset_ts"] = int(reset_ts) if reset_ts is not None else None
    return group


class ClaudeLimitsTracker:
    """The last known Claude usage windows, thread-safe, persisted to data/claude_limits.json.

    Serves the same payload shape as CodexLimitsTracker: {"updated_at", "updated_at_iso", "groups": {"claude": ...}}.
    Unlike it there is no thread: `record` is called with the rate-limit event of every run, successful or failed.
    The file keeps the windows as recorded; the group is computed at read time, because it depends on the clock."""

    def __init__(self, storage_path: str = CLAUDE_LIMITS_FILE, clock: Callable[[], float] = time.time):
        self.storage_path = storage_path
        self.clock = clock
        self._lock = threading.Lock()
        # Held from the change of the windows to the end of its write: concurrent runs write the file one at a
        # time and in the order of their changes (they share one temp path, and the last change must be the file).
        self._save_lock = threading.Lock()
        self._windows: Dict[str, Dict[str, Any]] = {}
        self._updated_at: Optional[int] = None
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            windows = data["windows"]
            if not isinstance(windows, dict) or not all(isinstance(w, dict) for w in windows.values()):
                raise ValueError("'windows' is not an object of objects")
            with self._lock:
                self._windows = {key: windows[key] for key in CLAUDE_WINDOWS if key in windows}
                self._updated_at = data.get("updated_at")
        except Exception as e:
            logger.warning("Could not read cached claude limits file: %s", e)

    def _save_to_disk(self, data: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            temp_path = f"{self.storage_path}.tmp.{os.getpid()}"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.storage_path)
        except Exception as e:
            logger.error("Failed to write claude limits to %s: %s", self.storage_path, e)

    def _snapshot(self) -> Dict[str, Any]:
        """The file's content; called under `_lock`."""
        return {
            "updated_at": self._updated_at,
            "updated_at_iso": _iso(self._updated_at),
            "windows": {key: dict(window) for key, window in self._windows.items()},
        }

    def run_answered(self) -> None:
        """A run has just been answered, so no window refuses calls: a window still recorded `rejected` (the run's
        event did not describe it, or the run printed no event) is forgotten and counts as unused until a run
        reports it. Without this a limit reset before its recorded time keeps the node at 0 remaining though it
        answers."""
        with self._save_lock:
            with self._lock:
                stale = [key for key, window in self._windows.items() if window.get("status") == STATUS_REJECTED]
                if not stale:
                    return
                for key in stale:
                    del self._windows[key]
                self._updated_at = int(self.clock())
                snapshot = self._snapshot()
            self._save_to_disk(snapshot)
        logger.info("claude answered a run while %s was recorded rejected: the record is dropped",
                    ", ".join(stale))

    def record(self, info: Any) -> None:
        """Take a run's last `rate_limit_info`. A window the event does not describe keeps its last record."""
        windows = parse_claude_rate_limit(info)
        if not windows:
            logger.warning("claude rate-limit event describes no known window (%s): limits not updated",
                           ", ".join(CLAUDE_WINDOWS))
            return
        with self._save_lock:
            now = self.clock()
            with self._lock:
                for key, window in windows.items():
                    self._windows[key] = dict(window, recorded_at=int(now))
                self._updated_at = int(now)
                snapshot = self._snapshot()
                group = claude_group(self._windows, now)
            self._save_to_disk(snapshot)
        logger.info(
            "Updated claude limits: 5h utilization=%.2f (remaining %.2f of 1.00) wk utilization=%.2f "
            "(remaining %.2f of 1.00) reached=%s",
            group["five_hour_utilization"], group["five_hour_remaining"],
            group["weekly_utilization"], group["weekly_remaining"], group["limit_reached"],
        )

    def get_limits(self) -> Dict[str, Any]:
        """The /claude/limits payload; always available (before the first run: `known: false`, nothing used)."""
        with self._lock:
            group = claude_group(self._windows, self.clock())
            updated_at = self._updated_at
        return {"updated_at": updated_at, "updated_at_iso": _iso(updated_at), "groups": {"claude": group}}

    def claude_group(self) -> Dict[str, Any]:
        return self.get_limits()["groups"]["claude"]
