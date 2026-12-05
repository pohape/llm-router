"""Execution of prompts through the Codex CLI (`codex exec`, ChatGPT subscription) via subprocess.

The answer has the same shape as an agy worker's: `status`, `response`, `structured_output` (json_schema requests),
`conversation_id`, `duration_seconds`, `usage`; plus `model`, the Codex model that answered. Failures raise
AgyExecutionError with the HTTP status the router already understands for agy: 429 for an exhausted usage limit
(the text carries RESOURCE_EXHAUSTED, so the router keeps the worker out until the reset), 504 for a timeout,
502 for everything else (auth expired, CLI failure)."""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from executor import AgyExecutionError

logger = logging.getLogger("llm-router.codex")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# codex runs with this empty directory as its working root: nothing of the repo is in its view.
CODEX_WORKSPACE_DIR = os.path.join(BASE_DIR, "codex_workspace")
# Replaces Codex's built-in coding-agent instructions (about 7k tokens of tool and repo guidance): the router's
# model only answers, as the OpenAI-compatible fallback does with the same prompt.
CODEX_INSTRUCTIONS_FILE = os.path.join(BASE_DIR, "codex_instructions.md")

VALID_CODEX_EFFORTS = ("low", "medium", "high", "xhigh")

# Every tool-bearing Codex feature that is on by default in codex-cli 0.172.0, switched off per call. With the
# read-only sandbox and `-c web_search="disabled"` the model has no tool left to call: a probe asking it to run
# `ls /` answered without running anything. Code mode fails closed when its host is disabled (Codex logs one
# `error` item saying so; it is not a failure of the call).
CODEX_DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "code_mode_host", "multi_agent", "apps", "plugins", "image_generation",
    "view_image", "browser_use", "computer_use", "in_app_browser", "goals", "sleep_tool", "skill_search",
    "tool_suggest", "hooks",
)

# Texts of Codex's own refusal when the subscription's usage limit is used up (CodexErr::UsageLimitReached:
# "You've hit your usage limit. ... try again at ..."; the backend error code is usage_limit_reached).
CODEX_QUOTA_MARKERS = ("usage limit", "usage_limit_reached")
# Texts of an expired or missing ChatGPT login.
CODEX_AUTH_MARKERS = ("401 unauthorized", "not logged in", "please log in", "refresh token", "codex login")

# How much of codex's stderr an error keeps.
STDERR_TAIL_CHARS = 500


@dataclass
class CodexConfig:
    """The node's own Codex backend: every value comes from config.yaml, nothing is defaulted in code."""
    binary: str
    model: str
    reasoning_effort: str
    timeout: int
    max_inflight: Optional[int] = None


def resolve_codex_binary() -> Optional[str]:
    """Find the codex CLI in PATH or ~/.local/bin."""
    found = shutil.which("codex")
    if found:
        return found
    user_local = os.path.expanduser("~/.local/bin/codex")
    if os.path.isfile(user_local) and os.access(user_local, os.X_OK):
        return user_local
    return None


def build_codex_command(cfg: CodexConfig, schema_path: Optional[str]) -> List[str]:
    """The `codex exec` command line; the prompt goes to stdin (`-`), so its size is not bound by argv limits."""
    cmd = [
        cfg.binary, "exec",
        "--json",                  # JSONL events on stdout
        "--ephemeral",             # no session files
        "--skip-git-repo-check",
        "--ignore-user-config",    # the owner's ~/.codex/config.toml (model, MCP, features) is not loaded; auth is
        "--ignore-rules",
        "-s", "read-only",
        "-C", CODEX_WORKSPACE_DIR,
        "-m", cfg.model,
        "-c", f"model_reasoning_effort={json.dumps(cfg.reasoning_effort)}",
        "-c", 'web_search="disabled"',
        "-c", f"model_instructions_file={json.dumps(CODEX_INSTRUCTIONS_FILE)}",
    ]
    for feature in CODEX_DISABLED_FEATURES:
        cmd.extend(["--disable", feature])
    if schema_path is not None:
        cmd.extend(["--output-schema", schema_path])
    cmd.append("-")
    return cmd


def parse_codex_events(stdout: str) -> Dict[str, Any]:
    """Pick out of `codex exec --json` output: thread id, the last agent message, usage, the failure text.

    Events seen with codex-cli 0.172.0:
      {"type":"thread.started","thread_id":"..."}
      {"type":"item.completed","item":{"type":"agent_message","text":"{\"answer\":\"pong\"}"}}
      {"type":"turn.completed","usage":{"input_tokens":15115,"cached_input_tokens":0,"output_tokens":35,
                                        "reasoning_output_tokens":14}}
      {"type":"error","message":"Reconnecting... 2/5 (unexpected status 401 Unauthorized: ...)"}
      {"type":"turn.failed","error":{"message":"unexpected status 401 Unauthorized: ..."}}
    """
    out: Dict[str, Any] = {"thread_id": None, "message": None, "usage": None, "failed": None, "last_error": None}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "thread.started":
            out["thread_id"] = event.get("thread_id")
        elif kind == "item.completed":
            item = event.get("item") or {}
            if isinstance(item, dict) and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                out["message"] = item["text"]
        elif kind == "turn.completed":
            usage = event.get("usage")
            out["usage"] = usage if isinstance(usage, dict) else {}
        elif kind == "turn.failed":
            err = event.get("error") or {}
            out["failed"] = str(err.get("message") if isinstance(err, dict) else err)
        elif kind == "error":
            out["last_error"] = str(event.get("message"))
    return out


def normalize_codex_usage(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Codex usage in the agy worker's keys; cached input is part of input_tokens (as the client counts it)."""
    usage = usage or {}

    def num(key: str) -> int:
        value = usage.get(key)
        return int(value) if isinstance(value, (int, float)) else 0

    input_tokens, output_tokens = num("input_tokens"), num("output_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "thinking_tokens": num("reasoning_output_tokens"),
        "cache_read_tokens": num("cached_input_tokens"),
    }


def classify_codex_failure(text: str) -> int:
    """HTTP status for a failed codex run: 429 usage limit, 502 anything else (auth included)."""
    low = text.lower()
    if any(marker in low for marker in CODEX_QUOTA_MARKERS):
        return 429
    return 502


def is_auth_failure(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in CODEX_AUTH_MARKERS)


def execute_codex_prompt(
    cfg: CodexConfig,
    prompt: str,
    timeout_seconds: int,
    json_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one `codex exec` and return the answer in the agy worker's shape, or raise AgyExecutionError."""
    if not prompt or not prompt.strip():
        raise AgyExecutionError("Prompt cannot be empty", status_code=400)
    if json_schema is not None and (not isinstance(json_schema, dict) or json_schema.get("type") != "object"):
        raise AgyExecutionError(
            "'json_schema' must be a JSON object whose root has \"type\": \"object\"",
            status_code=400
        )

    os.makedirs(CODEX_WORKSPACE_DIR, exist_ok=True)
    schema_dir = tempfile.mkdtemp(prefix="llm-router-codex-")
    schema_path = None
    try:
        if json_schema is not None:
            schema_path = os.path.join(schema_dir, "schema.json")
            with open(schema_path, "w", encoding="utf-8") as f:
                json.dump(json_schema, f)
        cmd = build_codex_command(cfg, schema_path)
        logger.info("Executing codex: model=%s effort=%s prompt_len=%d timeout=%ds",
                    cfg.model, cfg.reasoning_effort, len(prompt), timeout_seconds)
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, timeout=timeout_seconds,
                check=False, cwd=CODEX_WORKSPACE_DIR,
            )
        except subprocess.TimeoutExpired:
            logger.error("codex execution timed out after %ds", timeout_seconds)
            raise AgyExecutionError(f"Prompt execution timed out after {timeout_seconds} seconds", status_code=504)
        except OSError as e:
            logger.error("Failed to run codex process: %s", e)
            raise AgyExecutionError(f"Subprocess execution failed: {e}", status_code=500)
        duration = round(time.monotonic() - started, 2)
    finally:
        shutil.rmtree(schema_dir, ignore_errors=True)

    events = parse_codex_events(proc.stdout)
    failure = events["failed"]
    if failure is None and proc.returncode != 0:
        failure = events["last_error"] or proc.stderr.strip()[-STDERR_TAIL_CHARS:] or \
            f"codex exited with code {proc.returncode}"
    if failure is not None:
        code = classify_codex_failure(failure)
        kind = "usage limit reached" if code == 429 else ("auth error" if is_auth_failure(failure) else "error")
        logger.warning("codex %s (exit %d): %s", kind, proc.returncode, failure[:300])
        raise AgyExecutionError(
            f"codex {kind}: {failure}",
            status_code=code,
            # `error`, not `stderr`: the router's cooldown reason shows details.stderr first, and codex's stderr
            # is log noise; the failure text is what tells why.
            details={"returncode": proc.returncode, "error": failure,
                     "stderr_tail": proc.stderr.strip()[-STDERR_TAIL_CHARS:]},
        )

    text = events["message"] or ""
    result: Dict[str, Any] = {
        "status": "SUCCESS",
        "response": text,
        "conversation_id": events["thread_id"],
        "duration_seconds": duration,
        "model": cfg.model,
        "usage": normalize_codex_usage(events["usage"]),
    }
    if json_schema is not None:
        try:
            parsed = json.loads(text) if text.strip() else None
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            result["structured_output"] = parsed
        else:
            # Same as agy: a 2xx answer without structured_output, which the router counts as a refusal.
            logger.warning("codex answered a json_schema request without a JSON object: message_len=%d head=%s",
                           len(text), json.dumps(text[:300]))
    return result
