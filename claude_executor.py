"""Execution of prompts through the Claude Code CLI (`claude -p`, claude.ai subscription) via subprocess.

The answer has the same shape as a Codex worker's: `status`, `response`, `structured_output` (json_schema requests),
`conversation_id`, `duration_seconds`, `model`, `usage`. Failures raise AgyExecutionError with the HTTP status the
router already understands: 429 for a reached usage limit (the worker endpoint adds RESOURCE_EXHAUSTED and the reset
time, so the router keeps the worker out until the reset), 504 for a timeout, 502 for everything else."""

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from claude_limits import usage_limit_reset
from executor import AgyExecutionError

logger = logging.getLogger("llm-router.claude")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# claude runs with this empty directory as its working root: nothing of the repo is in its view.
CLAUDE_WORKSPACE_DIR = os.path.join(BASE_DIR, "claude_workspace")

VALID_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Replaces Claude Code's built-in coding-agent system prompt: the router's model only answers, as the Codex backend
# and the OpenAI-compatible fallback do with the same prompt (the same intent as codex_instructions.md).
CLAUDE_SYSTEM_PROMPT = (
    "You answer the user directly in one final message. Never run commands, read files or browse. "
    "When an output schema is given, the answer is exactly one JSON object that matches it."
)

# With this variable set the CLI bills an API key instead of the subscription login: it never reaches the child.
CLAUDE_REMOVED_ENV = ("ANTHROPIC_API_KEY",)
# No CLAUDE.md files and no auto memory in the run: the prompt is all the model gets.
CLAUDE_ADDED_ENV = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

# The result subtype of a json_schema run whose model never produced an object the schema accepts (Claude Code
# docs; not seen on this machine). It depends on the request, not on the node's health: answered like Codex's
# non-JSON final message, HTTP 200 without `structured_output`, which the router counts as a refusal without cooldown.
SUBTYPE_SUCCESS = "success"
SUBTYPE_NO_STRUCTURED_OUTPUT = "error_max_structured_output_retries"

# How much of claude's stderr an error keeps.
STDERR_TAIL_CHARS = 500


@dataclass
class ClaudeConfig:
    """The node's own Claude backend: every value comes from config.yaml, nothing is defaulted in code."""
    binary: str
    model: str
    effort: str
    timeout: int


def resolve_claude_binary() -> Optional[str]:
    """Find the claude CLI in PATH or ~/.local/bin."""
    found = shutil.which("claude")
    if found:
        return found
    user_local = os.path.expanduser("~/.local/bin/claude")
    if os.path.isfile(user_local) and os.access(user_local, os.X_OK):
        return user_local
    return None


def build_claude_command(cfg: ClaudeConfig, json_schema: Optional[Dict[str, Any]]) -> List[str]:
    """The `claude -p` command line; the prompt goes to stdin, so its size is not bound by argv limits.

    No `--bare`: it refuses the OAuth (subscription) login."""
    cmd = [
        cfg.binary, "-p",
        "--model", cfg.model,
        "--effort", cfg.effort,
        "--output-format", "stream-json",   # one JSON event per line: the rate-limit event and the result
        "--verbose",                        # stream-json needs it in print mode
    ]
    if json_schema is not None:
        cmd.extend(["--json-schema", json.dumps(json_schema)])
    cmd.extend([
        "--tools", "",                      # no built-in tool
        "--strict-mcp-config",              # no MCP server of the owner's configuration
        "--setting-sources", "",            # no user, project or local settings (hooks, permissions, plugins)
        "--no-session-persistence",         # no session files
        "--disable-slash-commands",         # no skills, no commands
        "--system-prompt", CLAUDE_SYSTEM_PROMPT,
    ])
    return cmd


def claude_environment() -> Dict[str, str]:
    """The process environment for the CLI: ours minus CLAUDE_REMOVED_ENV, plus CLAUDE_ADDED_ENV."""
    env = {key: value for key, value in os.environ.items() if key not in CLAUDE_REMOVED_ENV}
    env.update(CLAUDE_ADDED_ENV)
    return env


def parse_claude_events(stdout: str) -> Dict[str, Any]:
    """Pick out of `claude -p --output-format stream-json` output: the final `result` event and the LAST
    `rate_limit_info`. Events seen with Claude Code 2.1.348 (system, assistant and the rest are ignored):
      {"type":"rate_limit_event","rate_limit_info":{"status":"allowed","rateLimitType":"five_hour", ...}}
      {"type":"result","subtype":"success","is_error":false,"result":"{\"answer\":\"pong\"}",
       "structured_output":{"answer":"pong"},"session_id":"...","usage":{"input_tokens":2,
       "cache_creation_input_tokens":22311,"cache_read_input_tokens":0,"output_tokens":20350,
       "output_tokens_details":{"thinking_tokens":19400}},"modelUsage":{"claude-haiku-5-5":{...}}}
    """
    out: Dict[str, Any] = {"result": None, "rate_limit": None}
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
        if kind == "result":
            out["result"] = event
        elif kind == "rate_limit_event" and isinstance(event.get("rate_limit_info"), dict):
            out["rate_limit"] = event["rate_limit_info"]
    return out


def normalize_claude_usage(usage: Any) -> Dict[str, int]:
    """Claude usage in the agy worker's keys; cache writes and cache reads are part of input_tokens (as the
    Codex backend counts cached input)."""
    usage = usage if isinstance(usage, dict) else {}

    def num(holder: Any, key: str) -> int:
        value = holder.get(key) if isinstance(holder, dict) else None
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    cache_read = num(usage, "cache_read_input_tokens")
    input_tokens = num(usage, "input_tokens") + num(usage, "cache_creation_input_tokens") + cache_read
    output_tokens = num(usage, "output_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "thinking_tokens": num(usage.get("output_tokens_details"), "thinking_tokens"),
        "cache_read_tokens": cache_read,
    }


def answering_model(result: Dict[str, Any], configured: str) -> str:
    """The key of the result's `modelUsage` (with several, the one with the most output tokens), else the
    configured model."""
    model_usage = result.get("modelUsage")
    if not isinstance(model_usage, dict) or not model_usage:
        return configured

    def output_tokens(name: str) -> float:
        entry = model_usage[name]
        value = entry.get("outputTokens") if isinstance(entry, dict) else None
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    return str(max(model_usage, key=output_tokens))


def _failure_text(result: Dict[str, Any]) -> str:
    """The human message of a failed `result` event: its `result` text, else its `errors`, else its subtype."""
    text = result.get("result")
    if isinstance(text, str) and text.strip():
        return text.strip()
    errors = result.get("errors")
    if errors:
        return json.dumps(errors, ensure_ascii=False)
    return f"result subtype {result.get('subtype')!r}"


def _as_text(captured: Any) -> str:
    """What subprocess captured before a timeout: bytes even in text mode, or nothing."""
    if isinstance(captured, bytes):
        return captured.decode("utf-8", errors="replace")
    return captured if isinstance(captured, str) else ""


def execute_claude_prompt(
    cfg: ClaudeConfig,
    prompt: str,
    timeout_seconds: int,
    json_schema: Optional[Dict[str, Any]] = None,
    on_rate_limit: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run one `claude -p` and return the answer in the agy worker's shape, or raise AgyExecutionError.

    `on_rate_limit` gets the run's last `rate_limit_info`, if the run printed one, whatever the outcome
    (the limits tracker has no other source)."""
    if not prompt or not prompt.strip():
        raise AgyExecutionError("Prompt cannot be empty", status_code=400)
    if json_schema is not None and (not isinstance(json_schema, dict) or json_schema.get("type") != "object"):
        raise AgyExecutionError(
            "'json_schema' must be a JSON object whose root has \"type\": \"object\"",
            status_code=400
        )

    def report(rate_limit: Optional[Dict[str, Any]]) -> None:
        if on_rate_limit is not None and rate_limit is not None:
            on_rate_limit(rate_limit)

    os.makedirs(CLAUDE_WORKSPACE_DIR, exist_ok=True)
    cmd = build_claude_command(cfg, json_schema)
    logger.info("Executing claude: model=%s effort=%s prompt_len=%d timeout=%ds",
                cfg.model, cfg.effort, len(prompt), timeout_seconds)
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout_seconds,
            check=False, cwd=CLAUDE_WORKSPACE_DIR, env=claude_environment(),
        )
    except subprocess.TimeoutExpired as e:
        logger.error("claude execution timed out after %ds", timeout_seconds)
        report(parse_claude_events(_as_text(e.stdout))["rate_limit"])
        raise AgyExecutionError(f"Prompt execution timed out after {timeout_seconds} seconds", status_code=504)
    except OSError as e:
        logger.error("Failed to run claude process: %s", e)
        raise AgyExecutionError(f"Subprocess execution failed: {e}", status_code=500)
    duration = round(time.monotonic() - started, 2)

    events = parse_claude_events(proc.stdout)
    rate_limit = events["rate_limit"]
    report(rate_limit)
    result = events["result"]
    stderr_tail = proc.stderr.strip()[-STDERR_TAIL_CHARS:]

    no_structured_output = (
        result is not None and json_schema is not None and result.get("subtype") == SUBTYPE_NO_STRUCTURED_OUTPUT
    )
    failure: Optional[str] = None
    if result is None:
        failure = stderr_tail or f"claude printed no result event (exit code {proc.returncode})"
    elif no_structured_output:
        pass
    elif result.get("is_error") or result.get("subtype") != SUBTYPE_SUCCESS:
        failure = _failure_text(result)
    elif proc.returncode != 0:
        failure = stderr_tail or f"claude exited with code {proc.returncode}"
    if failure is not None:
        limit_reached, resets_at = usage_limit_reset(rate_limit, failed=True)
        code = 429 if limit_reached else 502
        kind = "usage limit reached" if limit_reached else "error"
        logger.warning("claude %s (exit %d): %s", kind, proc.returncode, failure[:300])
        raise AgyExecutionError(
            f"claude {kind}: {failure}",
            status_code=code,
            # `error`, not `stderr`: the router's cooldown reason shows details.stderr first, and the failure
            # text is what tells why (as in the Codex backend).
            details={"returncode": proc.returncode, "error": failure, "stderr_tail": stderr_tail,
                     "resets_at": resets_at},
        )

    text = result.get("result")
    text = text if isinstance(text, str) else ""
    answer: Dict[str, Any] = {
        "status": "SUCCESS",
        "response": text,
        "conversation_id": result.get("session_id"),
        "duration_seconds": duration,
        "model": answering_model(result, cfg.model),
        "usage": normalize_claude_usage(result.get("usage")),
    }
    if json_schema is not None:
        parsed = result.get("structured_output")
        if not isinstance(parsed, dict) and not no_structured_output:
            try:
                parsed = json.loads(text) if text.strip() else None
            except json.JSONDecodeError:
                parsed = None
        if isinstance(parsed, dict):
            answer["structured_output"] = parsed
        else:
            # Same as agy and Codex: a 2xx answer without structured_output, which the router counts as a refusal.
            logger.warning("claude answered a json_schema request without a JSON object: subtype=%s "
                           "message_len=%d head=%s", result.get("subtype"), len(text), json.dumps(text[:300]))
    return answer
