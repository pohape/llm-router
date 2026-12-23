"""Worker endpoints: /health, /limits, and /chat."""

import logging
from typing import Any, Dict, Optional
from flask import Blueprint, g, jsonify, request

from config import SWITCHED_OFF_FIELD
from executor import AgyExecutionError, execute_prompt
from limiter import LimitsTracker

logger = logging.getLogger("llm-router.worker")


def _switchable(bp: Blueprint, section: str, tracker: Any, setting: Any) -> None:
    """Make a backend's blueprint switchable without a restart. `bp.backend` is (limits tracker, the backend's
    setting from config.yaml), or None while the backend is switched off (`<section>.enabled: false`, or no
    section): its endpoints then answer HTTP 503 with SWITCHED_OFF_FIELD set and nothing of the backend runs. The
    app replaces `bp.backend` on a config reload; a request reads it once, into `g.backend`, so a call in flight
    ends on what it began with."""
    bp.backend = (tracker, setting) if setting is not None else None

    @bp.before_request
    def refuse_when_switched_off():
        g.backend = bp.backend
        if g.backend is None:
            return jsonify({"error": f"The {section} backend is switched off by config ({section}.enabled)",
                            SWITCHED_OFF_FIELD: True}), 503
        return None


def create_worker_blueprint(tracker: Optional[LimitsTracker], agy_binary: Optional[str]) -> Blueprint:
    bp = Blueprint("worker", __name__)
    _switchable(bp, "agy", tracker, agy_binary)

    @bp.route("/limits", methods=["GET"])
    def get_limits():
        tracker, _ = g.backend
        data = tracker.get_limits()
        if not data:
            # If not yet populated by background thread, try fetching once synchronously
            data = tracker.fetch_current_limits()

        if not data:
            return jsonify({
                "error": "Limits data is currently unavailable. Please check agy CLI status."
            }), 503

        return jsonify(data)

    @bp.route("/chat", methods=["POST"])
    def chat():
        _, agy_binary = g.backend
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400

        body: Dict[str, Any] = request.get_json(silent=True) or {}
        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Missing or empty 'prompt' field in JSON body"}), 400

        model = body.get("model")
        if not model or not isinstance(model, str) or not model.strip():
            return jsonify({"error": "Missing or empty 'model' field in JSON body"}), 400

        clean_model = model.strip()
        output_format = str(body.get("output_format") or "json")
        effort = str(body.get("effort")) if body.get("effort") is not None else None
        timeout = body.get("timeout", 300)
        json_schema = body.get("json_schema")

        try:
            timeout_val = int(timeout)
        except (ValueError, TypeError):
            timeout_val = 300

        try:
            result = execute_prompt(
                agy_binary=agy_binary,
                prompt=prompt,
                model=clean_model,
                output_format=output_format,
                effort=effort,
                timeout_seconds=timeout_val,
                json_schema=json_schema
            )
            return jsonify(result)
        except AgyExecutionError as e:
            return jsonify({
                "error": e.message,
                "details": e.details
            }), e.status_code
        except Exception as e:
            logger.exception("Unexpected error executing prompt: %s", e)
            return jsonify({"error": f"Internal server error: {e}"}), 500

    return bp


def create_codex_blueprint(tracker, codex_config) -> Blueprint:
    """The node's Codex backend under /codex: /codex/limits and /codex/chat, same contract as /limits and /chat.

    /codex/chat ignores the request's `model` and `effort` (the router forwards its agy default model): the Codex
    model and reasoning effort come only from the node's `codex` config. The run's time limit is the smaller of
    the request's `timeout` and `codex.timeout`."""
    import threading

    from codex_executor import execute_codex_prompt
    from codex_limits import seconds_until_reset

    bp = Blueprint("codex_worker", __name__, url_prefix="/codex")
    _switchable(bp, "codex", tracker, codex_config)

    @bp.route("/limits", methods=["GET"])
    def codex_limits():
        tracker, _ = g.backend
        data = tracker.get_limits() or tracker.fetch_current_limits()
        if not data:
            return jsonify({"error": "Codex limits data is currently unavailable. Please check codex CLI status."}), 503
        return jsonify(data)

    @bp.route("/chat", methods=["POST"])
    def codex_chat():
        tracker, codex_config = g.backend
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        body: Dict[str, Any] = request.get_json(silent=True) or {}
        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Missing or empty 'prompt' field in JSON body"}), 400
        try:
            timeout_val = int(body.get("timeout", codex_config.timeout))
        except (ValueError, TypeError):
            timeout_val = codex_config.timeout
        timeout_val = max(1, min(timeout_val, codex_config.timeout))
        try:
            result = execute_codex_prompt(codex_config, prompt, timeout_val, json_schema=body.get("json_schema"))
            return jsonify(result)
        except AgyExecutionError as e:
            message = e.message
            if e.status_code == 429:
                # The router keeps a worker out until the reset only for a refusal carrying RESOURCE_EXHAUSTED and,
                # ideally, "Resets in <N>s": take the reset from the last usage read, then re-read in the background.
                reset = seconds_until_reset(tracker.codex_group())
                message = f"RESOURCE_EXHAUSTED: {message}" + (f" Resets in {reset}s." if reset else "")
                threading.Thread(target=tracker.fetch_current_limits, name="codex-limits-refresh", daemon=True).start()
            return jsonify({"error": message, "details": e.details}), e.status_code
        except Exception as e:
            logger.exception("Unexpected error executing codex prompt: %s", e)
            return jsonify({"error": f"Internal server error: {e}"}), 500

    return bp


def create_claude_blueprint(tracker, claude_config) -> Blueprint:
    """The node's Claude backend under /claude: /claude/limits and /claude/chat, same contract as /codex/limits and
    /codex/chat.

    /claude/chat ignores the request's `model` and `effort`: the Claude model and effort come only from the node's
    `claude` config. The run's time limit is the smaller of the request's `timeout` and `claude.timeout`.
    /claude/limits always answers: the tracker learns the limits only from the runs themselves."""
    import time

    from claude_executor import execute_claude_prompt

    bp = Blueprint("claude_worker", __name__, url_prefix="/claude")
    _switchable(bp, "claude", tracker, claude_config)

    @bp.route("/limits", methods=["GET"])
    def claude_limits():
        tracker, _ = g.backend
        return jsonify(tracker.get_limits())

    @bp.route("/chat", methods=["POST"])
    def claude_chat():
        tracker, claude_config = g.backend
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        body: Dict[str, Any] = request.get_json(silent=True) or {}
        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Missing or empty 'prompt' field in JSON body"}), 400
        try:
            timeout_val = int(body.get("timeout", claude_config.timeout))
        except (ValueError, TypeError):
            timeout_val = claude_config.timeout
        timeout_val = max(1, min(timeout_val, claude_config.timeout))
        try:
            result = execute_claude_prompt(claude_config, prompt, timeout_val, json_schema=body.get("json_schema"),
                                           on_rate_limit=tracker.record)
            tracker.run_answered()
            return jsonify(result)
        except AgyExecutionError as e:
            message = e.message
            if e.status_code == 429:
                # As for Codex: the router keeps a worker out until the reset only for a refusal carrying
                # RESOURCE_EXHAUSTED and, ideally, "Resets in <N>s". The reset is the rejected window's, taken from
                # the run's own rate-limit event.
                resets_at = e.details.get("resets_at")
                reset = int(resets_at - time.time()) if resets_at is not None else 0
                message = f"RESOURCE_EXHAUSTED: {message}" + (f" Resets in {reset}s." if reset > 0 else "")
            return jsonify({"error": message, "details": e.details}), e.status_code
        except Exception as e:
            logger.exception("Unexpected error executing claude prompt: %s", e)
            return jsonify({"error": f"Internal server error: {e}"}), 500

    return bp
