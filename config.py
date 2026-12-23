"""Configuration loading, validation, and structures for llm-router."""

from dataclasses import dataclass, field
import logging
import os
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import yaml

from alerts import TELEGRAM_CHAT_ID_RE, TELEGRAM_TOKEN_RE, TelegramConfig
from claude_executor import VALID_CLAUDE_EFFORTS, ClaudeConfig, resolve_claude_binary
from codex_executor import VALID_CODEX_EFFORTS, CodexConfig, resolve_codex_binary
from fallback import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    VALID_REASONING_EFFORTS,
    FallbackConfig,
)

logger = logging.getLogger("llm-router.config")

CONFIG_FILENAME = "config.yaml"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, CONFIG_FILENAME)


LOCAL_WORKER_NAME = "local"
LOCAL_CODEX_WORKER_NAME = "local-codex"
LOCAL_CLAUDE_WORKER_NAME = "local-claude"
BACKEND_AGY = "agy"
BACKEND_CODEX = "codex"
BACKEND_CLAUDE = "claude"
VALID_BACKENDS = (BACKEND_AGY, BACKEND_CODEX, BACKEND_CLAUDE)
# The paid API's name in the list of components (/health, the switch lines of the log).
FALLBACK_COMPONENT_NAME = "fallback"
# Top-level keys read only at startup (the listening socket, the auth hook, which blueprints are mounted). A change
# of one in config.yaml is in force after a restart, and the reload says so; every other key is applied hot.
RESTART_KEYS = ("is_worker", "is_router", "port", "user", "password")
# The field of a worker endpoint's HTTP 503 body that says "this backend is switched off by the node's config"
# (worker.py sets it, router.py reads it): not a fault of the worker, so the router starts no cooldown for it.
SWITCHED_OFF_FIELD = "switched_off"
# config.yaml is looked at (one stat call) at most this often.
CONFIG_CHECK_INTERVAL_SECONDS = 1.0
# Keys that existed before the rotation mode and are refused now, so a config carrying one does not silently lose
# the behaviour it asked for: the two mode sections, and the cap key of a `workers` entry, `codex` and `claude`.
REMOVED_MODE_SECTIONS = ("interleave", "priority")
REMOVED_CAP_KEY = "max_inflight"
# Upper bound of codex.timeout: the router's own attempt budget is the request's `timeout` anyway.
CODEX_MAX_TIMEOUT = 3600
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")


@dataclass
class WorkerTarget:
    host: str
    user: str
    password: str
    # Full base URL; None means https://<clean_host>. Only the hybrid node's own workers set it.
    url: Optional[str] = None
    # Which CLI the worker runs: agy (endpoints /limits, /chat), codex (/codex/limits, /codex/chat) or claude
    # (/claude/limits, /claude/chat).
    backend: str = BACKEND_AGY

    @property
    def clean_host(self) -> str:
        """Strip http:// or https:// and trailing slashes if accidentally included."""
        h = self.host.strip()
        if h.startswith("https://"):
            h = h[len("https://"):]
        elif h.startswith("http://"):
            h = h[len("http://"):]
        return h.rstrip("/")

    @property
    def base_url(self) -> str:
        """`url` if set, otherwise the standard https URL."""
        return self.url or f"https://{self.clean_host}"

    @property
    def name(self) -> str:
        """The worker's key in selection, cooldowns, /health and X-Routed-Worker: the host for an agy worker
        (unchanged), `codex@<host>` for a remote Codex worker, `local-codex` for the hybrid node's own Codex;
        `claude@<host>` and `local-claude` likewise for the Claude backend."""
        if self.backend == BACKEND_AGY or self.clean_host in (LOCAL_CODEX_WORKER_NAME, LOCAL_CLAUDE_WORKER_NAME):
            return self.clean_host
        return f"{self.backend}@{self.clean_host}"

    @property
    def endpoint_prefix(self) -> str:
        if self.backend == BACKEND_CLAUDE:
            return "/claude"
        return "/codex" if self.backend == BACKEND_CODEX else ""

    @property
    def limits_url(self) -> str:
        return f"{self.base_url}{self.endpoint_prefix}/limits"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}{self.endpoint_prefix}/chat"


def is_self_host(clean_host: str, port: int) -> bool:
    """Whether a configured worker host is this node itself (loopback, no port or our own port)."""
    name, _, host_port = clean_host.partition(":")
    return name.lower() in LOOPBACK_HOSTS and host_port in ("", str(port))


def local_worker_target(port: int, user: str, password: str) -> WorkerTarget:
    """This node's own worker, reached over plain HTTP on loopback with the app's own credentials."""
    return WorkerTarget(host=LOCAL_WORKER_NAME, user=user, password=password, url=f"http://127.0.0.1:{port}")


def local_codex_worker_target(port: int, user: str, password: str) -> WorkerTarget:
    """This node's own Codex backend: the same loopback app, endpoints under /codex."""
    return WorkerTarget(host=LOCAL_CODEX_WORKER_NAME, user=user, password=password, url=f"http://127.0.0.1:{port}",
                        backend=BACKEND_CODEX)


def local_claude_worker_target(port: int, user: str, password: str) -> WorkerTarget:
    """This node's own Claude backend: the same loopback app, endpoints under /claude."""
    return WorkerTarget(host=LOCAL_CLAUDE_WORKER_NAME, user=user, password=password, url=f"http://127.0.0.1:{port}",
                        backend=BACKEND_CLAUDE)


@dataclass
class AppConfig:
    is_worker: bool
    is_router: bool
    port: int
    user: str
    password: str
    default_model: Optional[str] = None
    workers: List[WorkerTarget] = field(default_factory=list)
    fallback: Optional[FallbackConfig] = None
    # This node's own Codex backend (worker side); None = not configured.
    codex: Optional[CodexConfig] = None
    # Rotation selection (router side): one ring over all workers; False = off, the ordinary selection.
    rotation: bool = False
    # This node's own Claude backend (worker side); None = not configured.
    claude: Optional[ClaudeConfig] = None
    # Telegram alerts of the router; None = alerts are only logged.
    telegram: Optional[TelegramConfig] = None
    # This node's own agy backend (worker side) is switched on; load_config sets it from `agy.enabled`.
    agy: bool = True
    # Every configured component by name, in config order, and whether it is switched on: the node's own backends
    # (`local`, `local-codex`, `local-claude`), each `workers` entry, the paid `fallback`. `workers`, `codex`,
    # `claude` and `fallback` above hold only the ones that are on.
    components: List[Tuple[str, bool]] = field(default_factory=list)


def parse_bool(value: Any) -> Optional[bool]:
    """Parse bool from boolean or integer (1/0) or string ('true'/'false')."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
    return None


def resolve_agy_binary() -> Optional[str]:
    """Find agy CLI in PATH or standard user location."""
    # 1. Standard PATH
    found = shutil.which("agy")
    if found:
        return found

    # 2. Common fallback location for agy
    user_local = os.path.expanduser("~/.local/bin/agy")
    if os.path.isfile(user_local) and os.access(user_local, os.X_OK):
        return user_local

    return None


def _validate_fallback_config(data: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Validate the optional 'fallback' section of the configuration."""
    results: List[Tuple[str, str]] = []

    fallback = data.get("fallback")
    if fallback is None:
        results.append(("OK", "No fallback section configured (OpenAI fallback disabled)."))
        return results

    if not isinstance(fallback, dict):
        results.append(("ERROR", "'fallback' must be a dictionary object."))
        return results

    enabled = parse_bool(fallback.get("enabled"))
    if enabled is None:
        results.append((
            "ERROR",
            "'fallback.enabled' must be true/false, but got: "
            f"{repr(fallback.get('enabled'))}",
        ))
        return results

    if not enabled:
        results.append(("OK", "Fallback is explicitly disabled (enabled: false)."))
        return results

    # Fallback is enabled — validate required fields
    api_key = fallback.get("api_key")
    if not api_key or not isinstance(api_key, str) or not api_key.strip():
        results.append(("ERROR", "'fallback.api_key' is required when fallback is enabled."))
    elif api_key.strip() == "sk-your-api-key-here":
        results.append(("WARN", "'fallback.api_key' contains placeholder value 'sk-your-api-key-here'."))
    else:
        # Show first 8 + last 4 chars for identification
        clean_key = api_key.strip()
        masked = clean_key[:8] + "..." + clean_key[-4:] if len(clean_key) > 16 else "***"
        results.append(("OK", f"Fallback API key: {masked}"))

    raw_base_url = fallback.get("base_url")
    base_url = DEFAULT_BASE_URL if raw_base_url is None else str(raw_base_url).strip()
    if not base_url:
        results.append(("ERROR", "'fallback.base_url' must be a non-empty string."))
    elif not base_url.startswith("https://"):
        results.append(("WARN", f"'fallback.base_url' does not use HTTPS: '{base_url}'"))
    else:
        results.append(("OK", f"Fallback base URL: {base_url}"))

    raw_model = fallback.get("model")
    model = DEFAULT_MODEL if raw_model is None else str(raw_model).strip()
    if model:
        results.append(("OK", f"Fallback model: {model}"))
    else:
        results.append(("WARN", f"'fallback.model' is empty, will use default: {DEFAULT_MODEL}"))

    raw_timeout = fallback.get("timeout")
    timeout = DEFAULT_TIMEOUT if raw_timeout is None else raw_timeout
    if isinstance(timeout, int) and 1 <= timeout <= 600:
        results.append(("OK", f"Fallback timeout: {timeout}s"))
    else:
        results.append(("ERROR", f"'fallback.timeout' must be an integer between 1 and 600 (got: {timeout})"))

    raw_tokens = fallback.get("max_tokens")
    if raw_tokens is not None:
        if isinstance(raw_tokens, int) and 1 <= raw_tokens <= 128000:
            results.append(("OK", f"Fallback max_tokens: {raw_tokens}"))
        else:
            results.append(("ERROR", f"'fallback.max_tokens' must be an integer between 1 and 128000 (got: {raw_tokens})"))
    else:
        results.append(("OK", "Fallback max_tokens: unlimited (model default)"))

    raw_effort = fallback.get("reasoning_effort")
    if raw_effort is not None:
        if isinstance(raw_effort, str) and raw_effort.strip().lower() in VALID_REASONING_EFFORTS:
            results.append(("OK", f"Fallback reasoning_effort: '{raw_effort.strip().lower()}'"))
        else:
            results.append(("ERROR", f"'fallback.reasoning_effort' must be one of {sorted(list(VALID_REASONING_EFFORTS))} (got: {repr(raw_effort)})"))
    else:
        results.append(("OK", "Fallback reasoning_effort: not configured (model default)"))

    raw_tier = fallback.get("service_tier")
    if raw_tier is not None:
        if isinstance(raw_tier, str) and raw_tier.strip():
            results.append(("OK", f"Fallback service_tier: '{raw_tier.strip()}' (one retry on the default tier on HTTP 429)"))
        else:
            results.append(("ERROR", f"'fallback.service_tier' must be a non-empty string (got: {repr(raw_tier)})"))
    else:
        results.append(("OK", "Fallback service_tier: not sent (provider default)"))

    return results


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def agy_section_enabled(data: Dict[str, Any]) -> bool:
    agy = data.get("agy")
    return isinstance(agy, dict) and parse_bool(agy.get("enabled")) is True


def _validate_agy_config(data: Dict[str, Any], worker_val: Optional[bool]) -> List[Tuple[str, str]]:
    """The worker-side 'agy' section: required on a worker, its `enabled` is the switch of the node's agy backend."""
    agy = data.get("agy")
    if agy is None:
        if worker_val:
            return [("ERROR", "'agy' is required when 'is_worker' is true: 'agy: {enabled: true}' (enabled: false "
                              "switches the node's own agy backend off).")]
        return []
    if not isinstance(agy, dict):
        return [("ERROR", "'agy' must be a dictionary object.")]
    enabled = parse_bool(agy.get("enabled"))
    if enabled is None:
        return [("ERROR", f"'agy.enabled' must be true/false, but got: {repr(agy.get('enabled'))}")]
    if not enabled:
        return [("OK", "agy backend is explicitly disabled (enabled: false).")]
    if not worker_val:
        return [("ERROR", "'agy' is enabled but 'is_worker' is false: the agy backend runs on a worker.")]
    agy_bin = resolve_agy_binary()
    if not agy_bin:
        return [("ERROR", "Worker mode requires 'agy' CLI, but it was not found in PATH or ~/.local/bin/agy")]
    return [("OK", f"Found 'agy' CLI binary at: {agy_bin}")]


def codex_section_enabled(data: Dict[str, Any]) -> bool:
    codex = data.get("codex")
    return isinstance(codex, dict) and parse_bool(codex.get("enabled")) is True


def _validate_codex_config(data: Dict[str, Any], worker_val: Optional[bool]) -> List[Tuple[str, str]]:
    """The optional worker-side 'codex' section: every key required, nothing defaulted."""
    results: List[Tuple[str, str]] = []
    codex = data.get("codex")
    if codex is None:
        return results
    if not isinstance(codex, dict):
        return [("ERROR", "'codex' must be a dictionary object.")]
    enabled = parse_bool(codex.get("enabled"))
    if enabled is None:
        return [("ERROR", f"'codex.enabled' must be true/false, but got: {repr(codex.get('enabled'))}")]
    if not enabled:
        return [("OK", "Codex backend is explicitly disabled (enabled: false).")]
    if not worker_val:
        results.append(("ERROR", "'codex' is enabled but 'is_worker' is false: the Codex backend runs on a worker."))
    binary = resolve_codex_binary()
    if not binary:
        results.append(("ERROR", "'codex' is enabled, but the codex CLI was not found in PATH or ~/.local/bin/codex"))
    else:
        results.append(("OK", f"Found 'codex' CLI binary at: {binary}"))
    model = codex.get("model")
    if not isinstance(model, str) or not model.strip():
        results.append(("ERROR", "'codex.model' is required: a non-empty string (e.g. 'gpt-6-luna')."))
    else:
        results.append(("OK", f"Codex model: '{model.strip()}'"))
    effort = codex.get("reasoning_effort")
    if not isinstance(effort, str) or effort.strip().lower() not in VALID_CODEX_EFFORTS:
        results.append(("ERROR", f"'codex.reasoning_effort' is required, one of {list(VALID_CODEX_EFFORTS)} "
                                 f"(got: {repr(effort)})"))
    else:
        results.append(("OK", f"Codex reasoning_effort: '{effort.strip().lower()}'"))
    timeout = codex.get("timeout")
    if not _is_positive_int(timeout) or timeout > CODEX_MAX_TIMEOUT:
        results.append(("ERROR", f"'codex.timeout' is required: an integer between 1 and {CODEX_MAX_TIMEOUT} "
                                 f"(got: {repr(timeout)})"))
    else:
        results.append(("OK", f"Codex timeout: {timeout}s"))
    return results


def claude_section_enabled(data: Dict[str, Any]) -> bool:
    claude = data.get("claude")
    return isinstance(claude, dict) and parse_bool(claude.get("enabled")) is True


def _validate_claude_config(data: Dict[str, Any], worker_val: Optional[bool]) -> List[Tuple[str, str]]:
    """The optional worker-side 'claude' section: every key required, nothing defaulted."""
    results: List[Tuple[str, str]] = []
    claude = data.get("claude")
    if claude is None:
        return results
    if not isinstance(claude, dict):
        return [("ERROR", "'claude' must be a dictionary object.")]
    enabled = parse_bool(claude.get("enabled"))
    if enabled is None:
        return [("ERROR", f"'claude.enabled' must be true/false, but got: {repr(claude.get('enabled'))}")]
    if not enabled:
        return [("OK", "Claude backend is explicitly disabled (enabled: false).")]
    if not worker_val:
        results.append(("ERROR", "'claude' is enabled but 'is_worker' is false: the Claude backend runs on a worker."))
    binary = resolve_claude_binary()
    if not binary:
        results.append(("ERROR", "'claude' is enabled, but the claude CLI was not found in PATH or ~/.local/bin/claude"))
    else:
        results.append(("OK", f"Found 'claude' CLI binary at: {binary}"))
    model = claude.get("model")
    if not isinstance(model, str) or not model.strip():
        results.append(("ERROR", "'claude.model' is required: a non-empty string (e.g. 'claude-haiku-5-5')."))
    else:
        results.append(("OK", f"Claude model: '{model.strip()}'"))
    effort = claude.get("effort")
    if not isinstance(effort, str) or effort.strip().lower() not in VALID_CLAUDE_EFFORTS:
        results.append(("ERROR", f"'claude.effort' is required, one of {list(VALID_CLAUDE_EFFORTS)} "
                                 f"(got: {repr(effort)})"))
    else:
        results.append(("OK", f"Claude effort: '{effort.strip().lower()}'"))
    timeout = claude.get("timeout")
    if not _is_positive_int(timeout) or timeout > CODEX_MAX_TIMEOUT:
        results.append(("ERROR", f"'claude.timeout' is required: an integer between 1 and {CODEX_MAX_TIMEOUT} "
                                 f"(got: {repr(timeout)})"))
    else:
        results.append(("OK", f"Claude timeout: {timeout}s"))
    return results


def rotation_section_enabled(data: Dict[str, Any]) -> bool:
    rotation = data.get("rotation")
    return isinstance(rotation, dict) and parse_bool(rotation.get("enabled")) is True


def _validate_rotation_config(data: Dict[str, Any], router_val: Optional[bool]) -> List[Tuple[str, str]]:
    """The optional router-side 'rotation' section."""
    rotation = data.get("rotation")
    if rotation is None:
        return [("OK", "Rotation mode: off (no 'rotation' section).")] if router_val else []
    if not isinstance(rotation, dict):
        return [("ERROR", "'rotation' must be a dictionary object.")]
    enabled = parse_bool(rotation.get("enabled"))
    if enabled is None:
        return [("ERROR", f"'rotation.enabled' must be true/false, but got: {repr(rotation.get('enabled'))}")]
    if not enabled:
        return [("OK", "Rotation mode: explicitly off (enabled: false).")]
    if not router_val:
        return [("ERROR", "'rotation' is enabled but 'is_router' is false: rotation is a router mode.")]
    return [("OK", "Rotation mode: on, every call takes the next worker of one ring over all workers.")]


def _validate_removed_keys(data: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Keys of the removed interleave and priority modes and of the per-worker caps: an ERROR wherever one is
    still present (enabled or not), naming it."""
    results: List[Tuple[str, str]] = []
    for section in REMOVED_MODE_SECTIONS:
        if section in data:
            results.append(("ERROR", f"'{section}' was removed in favour of 'rotation' (one ring over all workers): "
                                     "delete the section and set 'rotation: {enabled: true}'."))
    capped = [f"'{section}.{REMOVED_CAP_KEY}'" for section in (BACKEND_CODEX, BACKEND_CLAUDE)
              if isinstance(data.get(section), dict) and REMOVED_CAP_KEY in data[section]]
    workers = data.get("workers") if isinstance(data.get("workers"), list) else []
    capped += [f"Worker #{idx + 1} '{REMOVED_CAP_KEY}'" for idx, w in enumerate(workers)
               if isinstance(w, dict) and REMOVED_CAP_KEY in w]
    for key in capped:
        results.append(("ERROR", f"{key} was removed in favour of 'rotation': per-worker caps no longer exist, "
                                 "delete the key."))
    return results


def _validate_telegram_config(data: Dict[str, Any], router_val: Optional[bool]) -> List[Tuple[str, str]]:
    """The optional top-level telegram_bot_token / telegram_chat_id: both or neither. Values are never echoed
    but the chat id."""
    token = data.get("telegram_bot_token")
    chat_id = data.get("telegram_chat_id")
    if token is None and chat_id is None:
        if router_val:
            return [("WARN", "Telegram alerts off: set 'telegram_bot_token' and 'telegram_chat_id' to be told when a "
                             "worker rejects the model or calls go to the paid fallback (alerts are only logged).")]
        return []
    results: List[Tuple[str, str]] = []
    if token is None or chat_id is None:
        missing = "telegram_chat_id" if token is not None else "telegram_bot_token"
        return [("ERROR", f"'{missing}' is missing: Telegram alerts need both 'telegram_bot_token' and "
                          "'telegram_chat_id'.")]
    if not isinstance(token, str) or not TELEGRAM_TOKEN_RE.match(token.strip()):
        results.append(("ERROR", "'telegram_bot_token' is not a Bot API token (expected '<bot id>:<secret>')."))
    if isinstance(chat_id, bool) or not isinstance(chat_id, (int, str)) \
            or not TELEGRAM_CHAT_ID_RE.match(str(chat_id).strip()):
        results.append(("ERROR", f"'telegram_chat_id' must be an integer chat id or '@channel' (got: {repr(chat_id)})."))
    if results:
        return results
    if not router_val:
        return [("WARN", "Telegram keys are set but 'is_router' is false: only the router sends alerts.")]
    return [("OK", f"Telegram alerts: on, chat {str(chat_id).strip()} (token set).")]


def _parse_telegram_config(data: Dict[str, Any]) -> Optional[TelegramConfig]:
    """The validated Telegram keys, None when absent."""
    token = data.get("telegram_bot_token")
    chat_id = data.get("telegram_chat_id")
    if token is None or chat_id is None:
        return None
    return TelegramConfig(bot_token=str(token).strip(), chat_id=str(chat_id).strip())


def validate_config_data(data: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Validate configuration dict.

    Returns list of tuples: (level, message) where level is 'OK', 'WARN', or
    'ERROR'.
    """
    results: List[Tuple[str, str]] = []

    # 1. Check is_worker & is_router
    raw_worker = data.get("is_worker")
    raw_router = data.get("is_router")

    worker_val = parse_bool(raw_worker)
    router_val = parse_bool(raw_router)

    if worker_val is None:
        results.append((
            "ERROR",
            "'is_worker' must be true/false (or 1/0), but got: "
            f"{repr(raw_worker)}",
        ))
    if router_val is None:
        results.append((
            "ERROR",
            "'is_router' must be true/false (or 1/0), but got: "
            f"{repr(raw_router)}",
        ))

    if worker_val is False and router_val is False:
        results.append((
            "ERROR",
            "Both 'is_worker' and 'is_router' are false. At least one mode must"
            " be enabled.",
        ))
    elif worker_val is True and router_val is True:
        results.append((
            "OK",
            "Running in hybrid mode (both Worker and Router are enabled).",
        ))
    elif worker_val is True:
        results.append(
            ("OK", "Role: Worker only (local agy execution enabled).")
        )
    elif router_val is True:
        results.append(
            ("OK", "Role: Router only (load balancing across remote workers).")
        )

    # 2. Check port
    port = data.get("port", 8741)
    if not isinstance(port, int) or port < 1 or port > 65535:
        results.append(
            ("ERROR", f"'port' must be an integer between 1 and 65535 (got: {port})")
        )
    else:
        results.append(("OK", f"Local listening port: {port}"))

    # 3. Check credentials
    user = data.get("user")
    password = data.get("password")
    if not user or not isinstance(user, str) or not user.strip():
        results.append(("ERROR", "'user' must be a non-empty string"))
    if not password or not isinstance(password, str) or not password.strip():
        results.append(("ERROR", "'password' must be a non-empty string"))

    if user == "admin" and password == "changeme":
        results.append((
            "WARN",
            "Default credentials 'admin:changeme' in use. Change them for"
            " production safety.",
        ))
    elif user and password:
        results.append(("OK", f"HTTP Basic Auth user: '{user}'"))

    # 4. Check worker requirements
    results.extend(_validate_agy_config(data, worker_val))

    # 5. Check router requirements
    if router_val:
        default_model = data.get("default_model")
        if not default_model or not isinstance(default_model, str) or not default_model.strip():
            results.append((
                "ERROR",
                "'default_model' is required when is_router is true (e.g. 'Gemini 4 Hydrogen (High)').",
            ))
        else:
            results.append(("OK", f"Router default model: '{default_model.strip()}'"))

        if worker_val and agy_section_enabled(data):
            results.append((
                "OK",
                f"Hybrid: the local worker joins routing as '{LOCAL_WORKER_NAME}'"
                f" (http://127.0.0.1:{port}).",
            ))

        workers = data.get("workers")
        if worker_val and not workers:
            pass  # hybrid: the local worker alone is a valid target list
        elif not isinstance(workers, list) or len(workers) == 0:
            results.append((
                "ERROR",
                "Router mode is enabled, but 'workers' list is missing or"
                " empty.",
            ))
        else:
            results.append(("OK", f"Configured {len(workers)} worker(s)"))
            seen_hosts = set()
            for idx, w in enumerate(workers):
                if not isinstance(w, dict):
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} is not a valid dictionary object.",
                    ))
                    continue
                w_host = w.get("host", "")
                w_user = w.get("user", "")
                w_pass = w.get("password", "")

                if not w_host or not isinstance(w_host, str):
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} has invalid or missing 'host'.",
                    ))
                else:
                    clean_h = WorkerTarget(w_host, "", "").clean_host
                    host_key = (clean_h, w.get("backend", BACKEND_AGY))
                    if host_key in seen_hosts:
                        results.append((
                            "WARN",
                            f"Worker #{idx + 1} duplicate host: '{clean_h}'.",
                        ))
                    seen_hosts.add(host_key)

                    if worker_val and is_self_host(clean_h, port):
                        results.append((
                            "WARN",
                            f"Worker #{idx + 1} '{clean_h}' is this node itself;"
                            " ignored, the local worker is added automatically.",
                        ))

                    if "example.com" in clean_h:
                        results.append((
                            "WARN",
                            f"Worker #{idx + 1} host uses placeholder domain:"
                            f" '{clean_h}'.",
                        ))

                if not w_user:
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} has invalid or missing 'user'.",
                    ))
                if not w_pass:
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} has invalid or missing 'password'.",
                    ))
                w_backend = w.get("backend", BACKEND_AGY)
                if w_backend not in VALID_BACKENDS:
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} 'backend' must be one of {list(VALID_BACKENDS)} (got: {repr(w_backend)}).",
                    ))
                w_enabled = parse_bool(w.get("enabled"))
                if w_enabled is None:
                    results.append((
                        "ERROR",
                        f"Worker #{idx + 1} 'enabled' is required: true/false, false switches the worker off "
                        f"(got: {repr(w.get('enabled'))}).",
                    ))
                elif not w_enabled:
                    results.append(("OK", f"Worker #{idx + 1} is switched off (enabled: false)."))

    # 6. Codex and Claude backends (worker side), rotation mode (router side), removed keys
    results.extend(_validate_codex_config(data, worker_val))
    if router_val and worker_val and codex_section_enabled(data):
        results.append((
            "OK",
            f"Hybrid: the local Codex backend joins routing as '{LOCAL_CODEX_WORKER_NAME}'"
            f" (http://127.0.0.1:{port}/codex).",
        ))
    results.extend(_validate_claude_config(data, worker_val))
    if router_val and worker_val and claude_section_enabled(data):
        results.append((
            "OK",
            f"Hybrid: the local Claude backend joins routing as '{LOCAL_CLAUDE_WORKER_NAME}'"
            f" (http://127.0.0.1:{port}/claude).",
        ))
    results.extend(_validate_rotation_config(data, router_val))
    results.extend(_validate_removed_keys(data))

    # 7. Check fallback configuration
    results.extend(_validate_fallback_config(data))

    # 8. Telegram alerts (router side)
    results.extend(_validate_telegram_config(data, router_val))

    return results


def _parse_fallback_config(data: Dict[str, Any]) -> Optional[FallbackConfig]:
    """Parse the fallback section from config data, returning None if disabled or missing."""
    fallback = data.get("fallback")
    if not fallback or not isinstance(fallback, dict):
        return None

    enabled = parse_bool(fallback.get("enabled"))
    if not enabled:
        return None

    api_key_val = fallback.get("api_key")
    if not api_key_val or not isinstance(api_key_val, str) or not api_key_val.strip():
        return None

    # Safe parsing of URL and model with fallback to defaults
    raw_base_url = fallback.get("base_url")
    base_url = str(raw_base_url).strip() if raw_base_url else DEFAULT_BASE_URL

    raw_model = fallback.get("model")
    model = str(raw_model).strip() if raw_model else DEFAULT_MODEL

    # Safe parsing of integer values
    raw_timeout = fallback.get("timeout")
    timeout = DEFAULT_TIMEOUT
    if raw_timeout is not None:
        try:
            timeout = int(raw_timeout)
        except (ValueError, TypeError):
            timeout = DEFAULT_TIMEOUT

    raw_max_tokens = fallback.get("max_tokens")
    max_tokens = None
    if raw_max_tokens is not None:
        try:
            val = int(raw_max_tokens)
            if val > 0:
                max_tokens = val
        except (ValueError, TypeError):
            max_tokens = None

    raw_effort = fallback.get("reasoning_effort")
    reasoning_effort = None
    if raw_effort and isinstance(raw_effort, str):
        clean_eff = raw_effort.strip().lower()
        if clean_eff in VALID_REASONING_EFFORTS:
            reasoning_effort = clean_eff

    raw_tier = fallback.get("service_tier")
    service_tier = raw_tier.strip() if isinstance(raw_tier, str) and raw_tier.strip() else None

    return FallbackConfig(
        api_key=api_key_val.strip(),
        base_url=base_url,
        model=model,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        service_tier=service_tier,
    )


def load_config(path: Optional[str] = None) -> AppConfig:
    """Load and validate configuration, returning AppConfig instance or exiting on fatal error."""
    return build_config(read_config_data(path or DEFAULT_CONFIG_PATH))


def read_config_data(config_path: str) -> Dict[str, Any]:
    """The YAML mapping of a config file, not validated yet."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found at: {config_path}\n"
            f"Please copy config.example.yaml to config.yaml and adjust settings."
        )

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Config file {config_path} is not valid YAML: {e}")

    if not isinstance(data, dict):
        raise ValueError(f"Config file {config_path} must define a YAML dictionary (got: {type(data).__name__})")
    return data


def build_config(data: Dict[str, Any]) -> AppConfig:
    """Validate a config mapping (the validation check_config.py prints) and build the AppConfig from it."""
    results = validate_config_data(data)
    errors = [msg for lvl, msg in results if lvl == "ERROR"]
    if errors:
        error_lines = "\n".join(f" - {err}" for err in errors)
        raise ValueError(f"Configuration validation failed:\n{error_lines}")

    is_worker = bool(parse_bool(data.get("is_worker")))
    is_router = bool(parse_bool(data.get("is_router")))
    port = int(data.get("port", 8741))
    user = str(data.get("user"))
    password = str(data.get("password"))
    hybrid = is_worker and is_router

    agy_enabled = is_worker and agy_section_enabled(data)
    codex_cfg = _parse_codex_config(data) if is_worker else None
    claude_cfg = _parse_claude_config(data) if is_worker else None

    components: List[Tuple[str, bool]] = []
    if is_worker:
        components.append((LOCAL_WORKER_NAME, agy_enabled))
        if data.get("codex") is not None:
            components.append((LOCAL_CODEX_WORKER_NAME, codex_cfg is not None))
        if data.get("claude") is not None:
            components.append((LOCAL_CLAUDE_WORKER_NAME, claude_cfg is not None))

    workers_list: List[WorkerTarget] = []
    if hybrid:
        if agy_enabled:
            workers_list.append(local_worker_target(port, user, password))
        if codex_cfg is not None:
            workers_list.append(local_codex_worker_target(port, user, password))
        if claude_cfg is not None:
            workers_list.append(local_claude_worker_target(port, user, password))
    if is_router and data.get("workers") and isinstance(data["workers"], list):
        for w in data["workers"]:
            if isinstance(w, dict) and w.get("host"):
                target = WorkerTarget(
                    host=str(w.get("host")),
                    user=str(w.get("user", "")),
                    password=str(w.get("password", "")),
                    backend=str(w.get("backend", BACKEND_AGY)),
                )
                if hybrid and is_self_host(target.clean_host, port):
                    continue  # already present as the local worker
                enabled = parse_bool(w.get("enabled")) is True
                components.append((target.name, enabled))
                if enabled:
                    workers_list.append(target)

    fallback_cfg = _parse_fallback_config(data)
    if is_router and data.get("fallback") is not None:
        components.append((FALLBACK_COMPONENT_NAME, fallback_cfg is not None))

    raw_default_model = data.get("default_model")
    default_model = str(raw_default_model).strip() if raw_default_model else None

    return AppConfig(
        is_worker=is_worker,
        is_router=is_router,
        port=port,
        user=user,
        password=password,
        default_model=default_model,
        workers=workers_list,
        fallback=fallback_cfg,
        codex=codex_cfg,
        rotation=is_router and rotation_section_enabled(data),
        claude=claude_cfg,
        telegram=_parse_telegram_config(data) if is_router else None,
        agy=agy_enabled,
        components=components,
    )


def _parse_codex_config(data: Dict[str, Any]) -> Optional[CodexConfig]:
    """The validated 'codex' section, None when absent or disabled."""
    if not codex_section_enabled(data):
        return None
    codex = data["codex"]
    return CodexConfig(
        binary=resolve_codex_binary(),
        model=codex["model"].strip(),
        reasoning_effort=codex["reasoning_effort"].strip().lower(),
        timeout=codex["timeout"],
    )


def _parse_claude_config(data: Dict[str, Any]) -> Optional[ClaudeConfig]:
    """The validated 'claude' section, None when absent or disabled."""
    if not claude_section_enabled(data):
        return None
    claude = data["claude"]
    return ClaudeConfig(
        binary=resolve_claude_binary(),
        model=claude["model"].strip(),
        effort=claude["effort"].strip().lower(),
        timeout=claude["timeout"],
    )


def config_file_signature(path: str) -> Optional[Tuple[int, int, int]]:
    """What tells one version of the file from another without reading it: (mtime, size, inode); None = no file."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def _flatten(value: Any, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    """(dotted key, scalar) of every leaf of a config mapping; a list item is numbered from 1, as 'Worker #1'."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _flatten(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _flatten(item, f"{prefix}[{index + 1}]")
    else:
        yield prefix, value


def changed_keys(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """Dotted names of the keys whose value differs between two config mappings (added and removed included).
    Names only: a value may be a secret."""
    flat_old, flat_new = dict(_flatten(old)), dict(_flatten(new))
    missing = object()
    return sorted(key for key in flat_old.keys() | flat_new.keys()
                  if flat_old.get(key, missing) != flat_new.get(key, missing))


class ConfigReloader:
    """Hot reload of config.yaml, the one source of the switches: no restart, no second state store, no endpoint.

    `check()` is called on every request and before every background poll cycle of the router; at most once in
    CONFIG_CHECK_INTERVAL_SECONDS it stats the file. A new version of the file (mtime, size or inode changed) is
    read and validated as check_config.py validates it:
    - valid: `apply` gets the new AppConfig and puts it in force for the next routing decision; a call in flight
      ends on what it began with. Every component whose `enabled` changed is logged once. A changed key of
      RESTART_KEYS is not applied (the value read at startup stays in force) and is named in a WARNING;
    - not valid: the configuration in force stays, one ERROR line says why. That version of the file is not read
      again: the next line comes only with the next change of the file.
    """

    def __init__(self, path: str, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()
        # Taken before the read: a change of the file between the two is seen by the next check.
        self._seen = config_file_signature(path)
        self._checked_at = clock()
        self._data = read_config_data(path)
        self.config = build_config(self._data)
        self._startup = {key: self._data.get(key) for key in RESTART_KEYS}
        # Set by the app: puts a new AppConfig in force.
        self.apply: Callable[[AppConfig], None] = lambda config: None
        # For /health: the file's current version was refused; the RESTART_KEYS that differ from the running ones.
        self.rejected = False
        self.restart_pending: List[str] = []

    def check(self) -> None:
        if self.clock() - self._checked_at < CONFIG_CHECK_INTERVAL_SECONDS:
            return
        with self._lock:
            if self.clock() - self._checked_at < CONFIG_CHECK_INTERVAL_SECONDS:
                return  # another thread has just looked
            self._checked_at = self.clock()
            signature = config_file_signature(self.path)
            if signature == self._seen:
                return
            self._seen = signature
            self._reload()

    def _reload(self) -> None:
        name = os.path.basename(self.path)
        try:
            data = read_config_data(self.path)
            written = build_config(data)  # the file as it is, restart keys included, must be a valid config
        except (OSError, ValueError) as e:
            self.rejected = True
            logger.error("%s changed but is not valid, the configuration in force stays as it was: %s",
                         name, " ".join(str(e).split()))
            return
        pending = [key for key in RESTART_KEYS if getattr(written, key) != getattr(self.config, key)]
        effective = dict(data)
        for key, value in self._startup.items():
            effective.pop(key, None)
            if value is not None:
                effective[key] = value
        try:
            config = build_config(effective)
        except ValueError as e:
            self.rejected = True
            logger.error("%s changed and is valid only after a restart (it changes %s), the configuration in force "
                         "stays as it was: %s", name, ", ".join(pending), " ".join(str(e).split()))
            return
        self.rejected = False
        self.restart_pending = pending
        for key in pending:
            logger.warning("%s: '%s' changed, takes effect after restart; the value read at startup stays in force",
                           name, key)
        hot = [key for key in changed_keys(self._data, data) if key not in RESTART_KEYS]
        logger.info("%s reloaded without a restart: %s", name,
                    "changed " + ", ".join(hot) if hot else "nothing that is applied hot changed")
        before, after = dict(self.config.components), dict(config.components)
        for component in sorted(before.keys() | after.keys()):
            was, now = before.get(component), after.get(component)
            if was == now:
                continue
            if now is None:
                logger.info("Component %s removed by config", component)
            elif was is None:
                logger.info("Component %s added by config, switched %s", component, "on" if now else "off")
            else:
                logger.info("Component %s switched %s by config", component, "on" if now else "off")
        self._data = data
        self.config = config
        self.apply(config)
