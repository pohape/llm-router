"""Entrypoint for llm-router application."""

import atexit
import logging
import signal
import sys
from typing import Optional
from flask import Flask, jsonify

from alerts import telegram_sender
from auth import setup_auth
from config import AppConfig, load_config, resolve_agy_binary
from claude_limits import ClaudeLimitsTracker
from codex_limits import CodexLimitsTracker
from limiter import LimitsTracker
from router import create_router_blueprint
from worker import create_claude_blueprint, create_codex_blueprint, create_worker_blueprint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("llm-router")


def create_app(config: Optional[AppConfig] = None) -> Flask:
    cfg = config or load_config()

    app = Flask(__name__)
    router_bp = None

    # Public endpoint (no Basic Auth): nothing from the config but worker host names may appear here.
    @app.route("/health", methods=["GET"], strict_slashes=False)
    def health_check():
        body = {
            "status": "ok",
            "is_worker": cfg.is_worker,
            "is_router": cfg.is_router
        }
        if router_bp is not None:
            if router_bp.rotation is not None:
                body["mode"] = "rotation"
            # A worker in cooldown after a refusal takes no calls: the router works, with less capacity.
            body["workers_in_cooldown"] = router_bp.refusal_cooldown.active()
            # Workers the background poll could not reach three times in a row, and the poll's own health.
            polled = router_bp.worker_poller.snapshot()
            stale = polled.pop("poller_stale")
            body.update(polled)
            if stale:
                body["poller_stale"] = True
            # A worker whose account quota is used up waits for its reset: nothing to act on, not degraded.
            body["workers_exhausted"] = router_bp.refusal_cooldown.exhausted()
            # No worker can take a call: every one is exhausted, in cooldown or offline, so all calls go to the fallback.
            unavailable = {
                w["host"]
                for w in body["workers_in_cooldown"] + body["workers_exhausted"] + body["workers_offline"]
            }
            body["fallback_only"] = bool(router_bp.worker_hosts) and all(
                host in unavailable for host in router_bp.worker_hosts
            )
            if body["workers_in_cooldown"] or body["workers_offline"] or stale or body["fallback_only"]:
                body["status"] = "degraded"
        return jsonify(body)

    # Enforce Basic Auth across all other endpoints
    setup_auth(
        app=app,
        expected_user=cfg.user,
        expected_password=cfg.password,
        public_paths={"/health"}
    )

    tracker: Optional[LimitsTracker] = None

    # Register Worker mode
    if cfg.is_worker:
        agy_bin = resolve_agy_binary()
        if not agy_bin:
            logger.error("Worker mode enabled, but 'agy' binary could not be found.")
            sys.exit(1)

        tracker = LimitsTracker(agy_binary=agy_bin, interval_seconds=60)
        tracker.start()

        worker_bp = create_worker_blueprint(tracker=tracker, agy_binary=agy_bin)
        app.register_blueprint(worker_bp)
        logger.info("Worker endpoints mounted (/limits, /chat)")

        # Graceful shutdown for tracker thread
        def shutdown_tracker():
            if tracker:
                tracker.stop()

        atexit.register(shutdown_tracker)

        # The node's own Codex backend, next to agy: /codex/limits and /codex/chat.
        if cfg.codex is not None:
            codex_tracker = CodexLimitsTracker(codex_binary=cfg.codex.binary, interval_seconds=60)
            codex_tracker.start()
            app.register_blueprint(create_codex_blueprint(codex_tracker, cfg.codex))
            atexit.register(codex_tracker.stop)
            logger.info("Codex endpoints mounted (/codex/limits, /codex/chat): model=%s effort=%s",
                        cfg.codex.model, cfg.codex.reasoning_effort)

        # The node's own Claude backend: /claude/limits and /claude/chat. No tracker thread: the limits come
        # only from the rate-limit event of each run.
        if cfg.claude is not None:
            claude_tracker = ClaudeLimitsTracker()
            app.register_blueprint(create_claude_blueprint(claude_tracker, cfg.claude))
            logger.info("Claude endpoints mounted (/claude/limits, /claude/chat): model=%s effort=%s",
                        cfg.claude.model, cfg.claude.effort)

    # Register Router mode
    if cfg.is_router:
        if not cfg.default_model:
            logger.error("Router mode enabled, but 'default_model' is not set.")
            sys.exit(1)

        router_bp = create_router_blueprint(
            workers=cfg.workers,
            default_model=cfg.default_model,
            fallback_config=cfg.fallback,
            rotation=cfg.rotation,
            alert_send=telegram_sender(cfg.telegram) if cfg.telegram is not None else None,
        )
        app.register_blueprint(router_bp)
        logger.info(
            "Router endpoints mounted (/router/status, /router/chat) with %d target worker(s), default_model='%s', "
            "Telegram alerts %s",
            len(cfg.workers),
            cfg.default_model,
            f"on (chat {cfg.telegram.chat_id})" if cfg.telegram is not None else "off (logged only)"
        )

    return app


def main():
    try:
        config = load_config()
    except Exception as e:
        logger.error("Configuration error: %s", e)
        sys.exit(1)

    app = create_app(config)
    if config.is_router:
        app.blueprints["router"].worker_poller.start()

    logger.info("Starting llm-router on 127.0.0.1:%d", config.port)
    logger.info("Modes: is_worker=%s, is_router=%s", config.is_worker, config.is_router)

    # Handle termination signals cleanly
    def handle_signal(sig, frame):
        logger.info("Received termination signal %d, exiting...", sig)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Run on localhost only; Caddy acts as external HTTPS reverse proxy.
    # threaded=True is required: in hybrid mode /router/chat calls this same process's /limits and /chat.
    app.run(host="127.0.0.1", port=config.port, threaded=True)


if __name__ == "__main__":
    main()
