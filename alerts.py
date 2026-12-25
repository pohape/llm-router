"""Telegram alerts of the router: a worker that rejects the model it is sent, and calls going to the paid fallback.

Both alerts are latched in memory, so an outage is told once, not once per call or per 15-minute cooldown:
- a model rejection: once per worker and model name, re-armed when that worker answers a call (HTTP 2xx);
- the paid fallback taking calls because no worker can: once, re-armed when any worker answers a call.
A restart of the router re-arms both.

Without telegram_bot_token / telegram_chat_id in config.yaml an alert is only logged.
"""

from dataclasses import dataclass
import logging
import re
import socket
import threading
from typing import Callable, Dict, Optional, Set

import requests

logger = logging.getLogger("llm-router.alerts")

TELEGRAM_SEND_URL = "https://api.telegram.org/bot{token}/sendMessage"
TELEGRAM_TIMEOUT_SECONDS = 10

# A Bot API token is "<bot id>:<secret>".
TELEGRAM_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]{20,}$")
# A chat id is a (possibly negative) integer; a public channel may be addressed as @name.
TELEGRAM_CHAT_ID_RE = re.compile(r"^(-?\d+|@[A-Za-z][A-Za-z0-9_]{3,})$")

# How much of a worker's rejection text an alert quotes.
ALERT_REJECTION_MAX_CHARS = 500

MODEL_HINT = "run `agy models` on the node and set the stable model code in default_model"


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str
    chat_id: str

    def __repr__(self) -> str:
        return f"TelegramConfig(bot_token=***, chat_id={self.chat_id!r})"


# Anything that looks like a credential is cut out of the text an alert quotes.
_SECRET_PATTERNS = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "sk-***"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE), "Bearer ***"),
    (re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{30,}"), "***"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), "***"),
    (re.compile(r"\bya29\.[0-9A-Za-z._-]+"), "***"),
    (re.compile(r"(?i)\b((?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|"
                r"authorization|key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',;}]+"), r"\1***"),
    (re.compile(r"[A-Za-z0-9_+/=-]{40,}"), "***"),
)


def redact(text: str) -> str:
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def send_telegram(config: TelegramConfig, text: str) -> bool:
    """Send one plain-text message; a failure is logged (without the token) and returns False."""
    try:
        resp = requests.post(
            TELEGRAM_SEND_URL.format(token=config.bot_token),
            json={"chat_id": config.chat_id, "text": text, "disable_web_page_preview": True},
            timeout=TELEGRAM_TIMEOUT_SECONDS,
        )
    except requests.exceptions.RequestException as e:
        logger.error("Telegram alert not sent: %s", redact(str(e).replace(config.bot_token, "***")))
        return False
    if resp.status_code != 200:
        logger.error("Telegram alert not sent: HTTP %d %s", resp.status_code,
                     redact(resp.text.replace(config.bot_token, "***"))[:300])
        return False
    return True


def telegram_sender(config: TelegramConfig) -> Callable[[str], None]:
    """A send function that never blocks the request path: each message goes from its own daemon thread."""
    def send(text: str) -> None:
        threading.Thread(target=send_telegram, args=(config, text), daemon=True, name="telegram-alert").start()
    return send


class RouterAlerts:
    """The latches of the router's alerts. `send` delivers a message (None = log only)."""

    def __init__(self, send: Optional[Callable[[str], None]] = None, router_host: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self.send = send
        self.router_host = router_host or socket.gethostname()
        # worker name -> model names whose rejection by that worker was alerted
        self._model_rejected: Dict[str, Set[str]] = {}
        self._fallback_alerted = False
        self._no_credits_alerted = False

    def _emit(self, text: str) -> None:
        text = redact(text)
        logger.warning("ALERT%s: %s", "" if self.send else " (Telegram not configured, logged only)",
                       text.replace("\n", " | "))
        if self.send is not None:
            self.send(text)

    def model_rejected(self, worker: str, model: str, rejection: str) -> bool:
        """A worker refused a call because it does not know `model`. True if this call sent the alert."""
        with self._lock:
            alerted = self._model_rejected.setdefault(worker, set())
            if model in alerted:
                return False
            alerted.add(model)
        self._emit(
            f"llm-router on {self.router_host}: worker {worker} does not recognize the model.\n"
            f"Model: {model}\n"
            f"Rejection: {rejection.strip()[:ALERT_REJECTION_MAX_CHARS]}\n"
            f"Fix: {MODEL_HINT}.\n"
            "Until then every call to this worker fails and goes to the paid fallback. "
            "Told once; re-armed when the worker answers a call."
        )
        return True

    def fallback_only(self, fallback_model: str, workers_state: str) -> bool:
        """No worker could take a call and it went to the paid fallback. True if this call sent the alert."""
        with self._lock:
            if self._fallback_alerted:
                return False
            self._fallback_alerted = True
        self._emit(
            f"llm-router on {self.router_host}: no free worker can take a call; calls go to the paid "
            f"fallback ({fallback_model}) and spend its balance.\n"
            f"Workers: {workers_state}\n"
            "Told once; re-armed when a worker answers a call."
        )
        return True

    def fallback_no_credits(self, fallback_model: str, error: str) -> bool:
        """The paid fallback refused a call because the account has no money. True if this call sent the alert."""
        with self._lock:
            if self._no_credits_alerted:
                return False
            self._no_credits_alerted = True
        self._emit(
            f"llm-router on {self.router_host}: the paid fallback ({fallback_model}) has no credits; calls that no "
            f"worker can take fail.\nError: {error.strip()[:ALERT_REJECTION_MAX_CHARS]}\n"
            "Fix: top up the API account. Told once per router process."
        )
        return True

    def worker_answered(self, worker: str) -> None:
        """The worker ran a call (HTTP 2xx): its model alerts and the fallback alert are re-armed."""
        with self._lock:
            self._model_rejected.pop(worker, None)
            self._fallback_alerted = False
