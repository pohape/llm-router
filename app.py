"""Entrypoint for llm-router application."""

import atexit
import logging
import signal
import sys
from typing import Optional
from flask import Flask, jsonify

from alerts import telegram_sender
from auth import setup_auth
from config import (DEFAULT_CONFIG_PATH, FALLBACK_COMPONENT_NAME, AppConfig, ConfigReloader, load_config,
                    resolve_agy_binary)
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


def create_app(config: Optional[AppConfig] = None, reloader: Optional[ConfigReloader] = None) -> Flask:
    """`reloader` (the entrypoint passes it) makes the app follow config.yaml without a restart: see ConfigReloader.
    `cfg` is the configuration read at startup; what a reload may change is read from `live`."""
    cfg = config or load_config()

    app = Flask(__name__)
    router_bp = None
    live = {"config": cfg}
    if reloader is not None:
        # Before the auth hook, so every request looks at the file (at most one stat call a second).
        app.before_request(reloader.check)

    # Public endpoint (no Basic Auth): nothing from the config but worker host names may appear here.
    @app.route("/health", methods=["GET"], strict_slashes=False)
    def health_check():
        body = {
            "status": "ok",
            "is_worker": cfg.is_worker,
            "is_router": cfg.is_router,
            # Every configured component and its switch in config.yaml, as in force now.
            "components": [
                {"name": name, "enabled": True} if enabled
                else {"name": name, "enabled": False, "state": "off by config"}
                for name, enabled in live["config"].components
            ],
        }
        if reloader is not None and reloader.rejected:
            # config.yaml on disk is not valid: the configuration shown here is the last valid one.
            body["config_rejected"] = True
        if reloader is not None and reloader.restart_pending:
            body["restart_pending"] = reloader.restart_pending
        if router_bp is not None:
            if router_bp.rotation is not None:
                body["mode"] = "rotation"
            # A worker in cooldown after a refusal takes no calls: the router works, with less capacity. A worker
            # switched off by config keeps its record but is not shown: it takes no calls by intent.
            hosts = router_bp.worker_hosts
            switched_on = set(hosts)
            body["workers_in_cooldown"] = [w for w in router_bp.refusal_cooldown.active() if w["host"] in switched_on]
            # Workers the background poll could not reach three times in a row, and the poll's own health.
            polled = router_bp.worker_poller.snapshot()
            stale = polled.pop("poller_stale")
            body.update(polled)
            if stale:
                body["poller_stale"] = True
            # A worker whose account quota is used up waits for its reset: nothing to act on, not degraded.
            body["workers_exhausted"] = [w for w in router_bp.refusal_cooldown.exhausted()
                                         if w["host"] in switched_on]
            # No worker can take a call: every one is exhausted, in cooldown or offline (or all are switched off by
            # config), so all calls go to the fallback.
            unavailable = {
                w["host"]
                for w in body["workers_in_cooldown"] + body["workers_exhausted"] + body["workers_offline"]
            }
            body["fallback_only"] = all(host in unavailable for host in hosts)
            # Every worker switched off by config with the fallback on is the intended state, not a fault: the
            # route that is left takes the calls. With the fallback off too nothing can take a call.
            off_on_purpose = not hosts and dict(live["config"].components).get(FALLBACK_COMPONENT_NAME, False)
            if (body["workers_in_cooldown"] or body["workers_offline"] or stale
                    or (body["fallback_only"] and not off_on_purpose)):
                body["status"] = "degraded"
        return jsonify(body)

    # Enforce Basic Auth across all other endpoints
    setup_auth(
        app=app,
        expected_user=cfg.user,
        expected_password=cfg.password,
        public_paths={"/health"}
    )

    # Register Worker mode: the endpoints of all three of the node's backends (agy: /limits, /chat; Codex: /codex/...;
    # Claude: /claude/...) are mounted, a backend that is switched off answers HTTP 503. `switch_backends` puts
    # the switches and settings of a configuration in force.
    worker_bp = codex_bp = claude_bp = None
    if cfg.is_worker:
        worker_bp = create_worker_blueprint(None, None)
        codex_bp = create_codex_blueprint(None, None)
        claude_bp = create_claude_blueprint(None, None)
        for backend_bp in (worker_bp, codex_bp, claude_bp):
            # Made at the backend's first switch-on and kept from then on: a switch-off stops its thread (no CLI
            # process of a switched-off backend is started), the limits it knows stay.
            backend_bp.tracker = None
            app.register_blueprint(backend_bp)
        logger.info("Worker endpoints mounted (/limits, /chat, /codex/limits, /codex/chat, /claude/limits, "
                    "/claude/chat)")

        # Graceful shutdown for the tracker threads
        def shutdown_trackers():
            for backend_bp in (worker_bp, codex_bp):
                if backend_bp.tracker is not None:
                    backend_bp.tracker.stop()

        atexit.register(shutdown_trackers)

    def switch_backends(new: AppConfig) -> None:
        """A backend that is on gets its tracker (started; `start` does nothing when the thread runs) and its
        setting; one that goes off has its thread stopped. `bp.backend` still tells what it was before this call."""
        agy_bin = resolve_agy_binary() if new.agy else None
        if new.agy and not agy_bin:
            logger.error("The agy backend is enabled, but 'agy' binary could not be found.")
            sys.exit(1)
        if agy_bin:
            if worker_bp.tracker is None:
                worker_bp.tracker = LimitsTracker(agy_binary=agy_bin, interval_seconds=60)
            worker_bp.tracker.agy_binary = agy_bin
            worker_bp.tracker.start()
        elif worker_bp.backend is not None:
            worker_bp.tracker.stop(wait=False)
        worker_bp.backend = (worker_bp.tracker, agy_bin) if agy_bin else None

        if new.codex is not None:
            if codex_bp.tracker is None:
                codex_bp.tracker = CodexLimitsTracker(codex_binary=new.codex.binary, interval_seconds=60)
            codex_bp.tracker.codex_binary = new.codex.binary
            codex_bp.tracker.start()
        elif codex_bp.backend is not None:
            codex_bp.tracker.stop(wait=False)
        codex_bp.backend = (codex_bp.tracker, new.codex) if new.codex is not None else None

        # No tracker thread: the Claude limits come only from the rate-limit event of each run.
        if new.claude is not None and claude_bp.tracker is None:
            claude_bp.tracker = ClaudeLimitsTracker()
        claude_bp.backend = (claude_bp.tracker, new.claude) if new.claude is not None else None

    def alert_sender(new: AppConfig):
        return telegram_sender(new.telegram) if new.telegram is not None else None

    def apply_config(new: AppConfig) -> None:
        """Put a configuration in force: the one read at startup, then every valid reload of config.yaml. The keys
        that need a restart (config.RESTART_KEYS) are the same in every `new`: ConfigReloader keeps them."""
        if cfg.is_worker:
            switch_backends(new)
        if router_bp is not None:
            router_bp.apply_config(new.workers, new.default_model, new.fallback, new.rotation, alert_sender(new))
        live["config"] = new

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
            alert_send=alert_sender(cfg),
        )
        app.register_blueprint(router_bp)
        logger.info(
            "Router endpoints mounted (/router/status, /router/chat) with %d target worker(s), default_model='%s', "
            "Telegram alerts %s",
            len(cfg.workers),
            cfg.default_model,
            f"on (chat {cfg.telegram.chat_id})" if cfg.telegram is not None else "off (logged only)"
        )

    apply_config(cfg)
    for name, enabled in cfg.components:
        logger.info("Component %s: %s", name, "on" if enabled else "off by config")
    if cfg.codex is not None:
        logger.info("Codex backend: model=%s effort=%s", cfg.codex.model, cfg.codex.reasoning_effort)
    if cfg.claude is not None:
        logger.info("Claude backend: model=%s effort=%s", cfg.claude.model, cfg.claude.effort)
    if reloader is not None:
        reloader.apply = apply_config
        if router_bp is not None:
            router_bp.worker_poller.before_cycle = reloader.check

    return app


def main():
    try:
        reloader = ConfigReloader(DEFAULT_CONFIG_PATH)
    except Exception as e:
        logger.error("Configuration error: %s", e)
        sys.exit(1)

    config = reloader.config
    app = create_app(config, reloader=reloader)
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
