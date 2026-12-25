"""OpenAI-compatible API fallback for when all workers are unavailable."""

import json
import random
import re
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import requests

logger = logging.getLogger("llm-router.fallback")

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT = 120
VALID_REASONING_EFFORTS = {"low", "medium", "high"}

# Flex has no spare capacity right now (HTTP 429 with error code `flex_unavailable`): retry on Flex after these
# waits in seconds, each with +-FLEX_RETRY_JITTER, unless the answer names its own wait (`retry-after-ms` /
# `Retry-After`) or says `x-should-retry: false`; then one call on the standard tier. About 7.5 min in all.
FLEX_RETRY_DELAYS_SECONDS = (30, 60, 120, 240)
FLEX_RETRY_JITTER = 0.2
FLEX_UNAVAILABLE_CODE = "flex_unavailable"
# The account has no money: retrying on any tier cannot help, the call fails at once.
NO_CREDITS_CODES = ("insufficient_quota",)
NO_CREDITS_TEXT = "no credits remaining"

# Indirections for tests.
_sleep = time.sleep
_jitter = random.uniform

# USD per 1M tokens: (input, cached input, output) by (model, served service_tier). The one place prices live;
# a model or tier missing here logs cost_usd=unknown. Reasoning tokens are billed as output (inside completion_tokens).
PRICES_PER_1M: Dict[Tuple[str, str], Tuple[float, float, float]] = {
    ("gpt-6-luna", "flex"): (0.05, 0.005, 0.25),
    ("gpt-6-luna", "default"): (0.10, 0.01, 0.50),
}


class FallbackError(Exception):
    """Raised when the fallback API call fails. `no_credits`: the account has no money left."""

    def __init__(self, message: str, status_code: int = 502, details: Optional[Dict[str, Any]] = None,
                 no_credits: bool = False):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        self.no_credits = no_credits


def _error_code_and_text(resp: requests.Response) -> Tuple[Optional[str], str]:
    """The `error.code` of an OpenAI error answer (None if absent) and its message text."""
    try:
        err = resp.json().get("error")
    except Exception:
        return None, str(resp.text)[:200]
    if isinstance(err, dict):
        code = err.get("code") if isinstance(err.get("code"), str) else None
        return code, str(err.get("message") or err)
    return None, str(err or resp.text)[:200]


def _no_credits(resp: requests.Response) -> bool:
    """The account has no money left: retrying on any tier cannot answer the call."""
    code, text = _error_code_and_text(resp)
    return code in NO_CREDITS_CODES or NO_CREDITS_TEXT in text.lower()


def _header(resp: requests.Response, name: str) -> Optional[str]:
    headers = getattr(resp, "headers", None)
    value = headers.get(name) if isinstance(headers, dict) or hasattr(headers, "items") else None
    return value if isinstance(value, str) else None


def _retry_wait_seconds(resp: requests.Response, default: float) -> float:
    """The wait the answer names (`retry-after-ms`, then `Retry-After` in seconds), else `default` +-jitter."""
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = _header(resp, name)
        if raw is not None:
            try:
                return max(float(raw) * scale, 0.0)
            except ValueError:
                pass
    return default * _jitter(1 - FLEX_RETRY_JITTER, 1 + FLEX_RETRY_JITTER)


@dataclass
class FallbackConfig:
    """Configuration for OpenAI-compatible API fallback."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: int = DEFAULT_TIMEOUT
    reasoning_effort: Optional[str] = None
    max_tokens: Optional[int] = None
    service_tier: Optional[str] = None


def normalize_usage(raw_usage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize token usage to be dual-compatible with both agy (input/output) and OpenAI (prompt/completion)."""
    if not raw_usage or not isinstance(raw_usage, dict):
        return {
            "input_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "thinking_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    try:
        prompt_tokens = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
    except (ValueError, TypeError):
        prompt_tokens = 0

    try:
        completion_tokens = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
    except (ValueError, TypeError):
        completion_tokens = 0

    try:
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    except (ValueError, TypeError):
        total_tokens = prompt_tokens + completion_tokens

    # Extract reasoning / thinking tokens if present
    reasoning_tokens = 0
    details = raw_usage.get("completion_tokens_details")
    if isinstance(details, dict):
        try:
            reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        except (ValueError, TypeError):
            reasoning_tokens = 0
    elif "thinking_tokens" in raw_usage:
        try:
            reasoning_tokens = int(raw_usage.get("thinking_tokens") or 0)
        except (ValueError, TypeError):
            reasoning_tokens = 0

    cached_tokens = 0
    prompt_details = raw_usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        try:
            cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        except (ValueError, TypeError):
            cached_tokens = 0

    return {
        # agy / Google Antigravity compatible keys
        "input_tokens": prompt_tokens,
        "cache_read_tokens": cached_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "thinking_tokens": reasoning_tokens,
        # OpenAI standard keys (backward compatibility)
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def price_key_model(model: str) -> str:
    """The priced model a served model id belongs to: the id itself or a dated snapshot of it (`<model>-YYYY-MM-DD`)."""
    for known, _ in PRICES_PER_1M:
        if model == known or re.fullmatch(re.escape(known) + r"-\d{4}-\d{2}-\d{2}", model):
            return known
    return model


def call_cost_usd(model: str, service_tier: Optional[str], usage: Dict[str, Any]) -> Optional[float]:
    """Cost of one call from its usage; None when the model/tier pair has no price. Cached tokens are part of
    prompt_tokens and are billed at the cached rate; an absent tier is the provider's default."""
    if not isinstance(model, str):
        return None
    prices = PRICES_PER_1M.get((price_key_model(model), service_tier or "default"))
    if prices is None:
        return None
    p_in, p_cached, p_out = prices
    cached = usage["cache_read_tokens"]
    uncached = max(usage["prompt_tokens"] - cached, 0)
    return (uncached * p_in + cached * p_cached + usage["completion_tokens"] * p_out) / 1_000_000


def schema_is_strict_compatible(schema: Any) -> bool:
    """OpenAI strict structured output needs every object to list all its properties in `required`
    and to set `additionalProperties: false`. The router refuses any other schema (HTTP 400), so the
    fallback always sends strict: true and its answer is guaranteed to match the schema."""
    if isinstance(schema, list):
        return all(schema_is_strict_compatible(item) for item in schema)
    if not isinstance(schema, dict):
        return True
    if schema.get("type") == "object":
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is not False or set(schema.get("required") or []) != set(props):
            return False
    nested = [v for k, v in schema.items() if k in ("properties", "$defs", "definitions")]
    children = [c for group in nested if isinstance(group, dict) for c in group.values()]
    children += [schema[k] for k in ("items", "anyOf", "oneOf", "allOf") if k in schema]
    return all(schema_is_strict_compatible(c) for c in children)


def _post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> requests.Response:
    """POST to the fallback API; transport failures become FallbackError (timeout 504, others 502)."""
    try:
        return requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.exceptions.Timeout:
        raise FallbackError(
            f"Fallback API timed out after {timeout}s",
            status_code=504
        )
    except requests.exceptions.ConnectionError as e:
        raise FallbackError(
            f"Fallback API connection error: {e}",
            status_code=502
        )
    except requests.exceptions.RequestException as e:
        raise FallbackError(
            f"Fallback API request error: {e}",
            status_code=502
        )


def call_openai_fallback(
    prompt: str,
    config: FallbackConfig,
    json_schema: Optional[Dict[str, Any]] = None,
    prompt_cache_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Call OpenAI-compatible chat completions API as a fallback.

    Args:
        prompt: The user prompt to send.
        config: Fallback configuration with API key, base URL, model, etc.
        json_schema: Optional JSON schema of the answer (the same field the agy worker takes); sent as
            structured output, the parsed object comes back in `structured_output`.
        prompt_cache_key: Optional; sent verbatim as OpenAI's `prompt_cache_key`, which routes calls sharing a
            prompt prefix to the same cache (better cached-input hit rate).

    The timeout is config.timeout in full: the fallback has its own time budget, independent of the
    request's `timeout` (which bounds each worker attempt) and of the time already spent on workers.
    Reasoning effort comes only from config: a request's effort targets the agy model variant
    and never carries over to the fallback model.

    Returns:
        Response dict in universal format matching agy worker responses.

    Raises:
        FallbackError: If the API call fails for any reason.
    """
    effective_timeout = config.timeout

    effective_effort: Optional[str] = None
    if config.reasoning_effort:
        clean_cfg = config.reasoning_effort.strip().lower()
        if clean_cfg in VALID_REASONING_EFFORTS:
            effective_effort = clean_cfg

    url = f"{config.base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "llm-router/1.0",
    }
    payload: Dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if config.max_tokens and config.max_tokens > 0:
        payload["max_tokens"] = config.max_tokens

    if effective_effort:
        payload["reasoning_effort"] = effective_effort

    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": json_schema,
                "strict": True,
            },
        }

    logger.info(
        "Calling fallback API: url=%s, model=%s, prompt_len=%d, timeout=%ds, effort=%s, service_tier=%s",
        url, config.model, len(prompt), effective_timeout, effective_effort, config.service_tier
    )

    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key

    if config.service_tier:
        payload["service_tier"] = config.service_tier

    start_time = time.time()
    resp = _post(url, headers, payload, effective_timeout)
    if resp.status_code == 429 and config.service_tier:
        code, _ = _error_code_and_text(resp)
        delays = list(FLEX_RETRY_DELAYS_SECONDS) if code == FLEX_UNAVAILABLE_CODE else []
        while resp.status_code == 429 and delays and _header(resp, "x-should-retry") != "false":
            if _error_code_and_text(resp)[0] != FLEX_UNAVAILABLE_CODE:
                break
            wait = _retry_wait_seconds(resp, delays.pop(0))
            logger.warning("Fallback API answered 429 %s on service_tier=%s; retrying on it in %.1f s",
                           FLEX_UNAVAILABLE_CODE, config.service_tier, wait)
            _sleep(wait)
            resp = _post(url, headers, payload, effective_timeout)
        if resp.status_code == 429 and not _no_credits(resp):
            # A tier with spare-capacity semantics (OpenAI Flex) still has no capacity: one call on the provider's
            # default tier, so the call is answered (at the default price) instead of lost.
            logger.warning("Fallback API answered 429 on service_tier=%s; one call on the default tier",
                           config.service_tier)
            payload.pop("service_tier")
            resp = _post(url, headers, payload, effective_timeout)

    duration_seconds = round(time.time() - start_time, 4)

    if resp.status_code != 200:
        # Extract error message cleanly from diverse API error formats
        error_detail = ""
        try:
            err_data = resp.json()
            err_obj = err_data.get("error")
            if isinstance(err_obj, dict):
                error_detail = str(err_obj.get("message") or err_obj)
            elif isinstance(err_obj, str):
                error_detail = err_obj
            else:
                error_detail = resp.text[:200]
        except Exception:
            error_detail = resp.text[:200]

        no_credits = _no_credits(resp)
        if no_credits:
            logger.error("Fallback API has no credits (HTTP %d): %s; the call fails, no retry on another tier",
                         resp.status_code, error_detail)
        raise FallbackError(
            f"Fallback API returned HTTP {resp.status_code}: {error_detail}",
            status_code=502 if resp.status_code >= 500 else resp.status_code,
            details={"http_status": resp.status_code, "body": error_detail},
            no_credits=no_credits,
        )

    try:
        data = resp.json()
    except Exception as e:
        raise FallbackError(
            f"Fallback API returned invalid JSON: {e}",
            status_code=502
        )

    try:
        content = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise FallbackError(
            f"Fallback API returned unexpected response structure: {e}",
            status_code=502,
            details={"raw_response": data}
        )

    structured_output = None
    if json_schema is not None:
        try:
            structured_output = json.loads(content)
        except ValueError:
            structured_output = None
        if not isinstance(structured_output, dict):
            raise FallbackError(
                f"Fallback API did not return a JSON object for json_schema: {content[:200]!r}",
                status_code=502,
            )

    conv_id = str(data.get("id") or uuid.uuid4())
    normalized_usage = normalize_usage(data.get("usage"))

    served_model = data.get("model", config.model)
    cost = call_cost_usd(served_model, data.get("service_tier"), normalized_usage)
    logger.info(
        "Fallback API usage: model=%s, service_tier=%s, duration=%.2fs, prompt_tokens=%d, cached_tokens=%d, "
        "completion_tokens=%d, reasoning_tokens=%d, cost_usd=%s, prompt_cache_key=%s",
        served_model,
        data.get("service_tier"),
        duration_seconds,
        normalized_usage["prompt_tokens"],
        normalized_usage["cache_read_tokens"],
        normalized_usage["completion_tokens"],
        normalized_usage["thinking_tokens"],
        "unknown" if cost is None else f"{cost:.6f}",
        prompt_cache_key,
    )

    result: Dict[str, Any] = {
        "status": "SUCCESS",
        "response": content,
        "conversation_id": conv_id,
        "duration_seconds": duration_seconds,
        "model": data.get("model", config.model),
        "source": "openai-fallback",
        "usage": normalized_usage,
    }
    if data.get("service_tier"):
        # The tier the provider actually served (it may differ from the requested one); prices differ per tier.
        result["service_tier"] = data["service_tier"]
    if structured_output is not None:
        result["structured_output"] = structured_output
    return result
