# llm-router

A lightweight, self-hosted HTTP API and load balancer for the `agy` CLI with automated quota-based routing and OpenAI-compatible fallback.

It allows you to expose local `agy` non-interactive CLI runs over secure HTTPS and distribute requests across multiple servers based on remaining 5-hour and weekly quotas. If all workers become unavailable or their quotas are exhausted, requests automatically fall back to an external OpenAI-compatible API provider (OpenAI, OpenRouter, Groq, Together, vLLM, etc.) with identical response formatting.

---

## Architecture & How It Works

`llm-router` can run on any server in one of three modes, controlled by explicit flags:

- **Worker** (`is_worker: true`, `is_router: false`):
  Runs on servers where the `agy` CLI is installed and authenticated. A background thread polls `agy -p /usage --output-format json` every 60 seconds and caches quota statistics in memory and `data/limits.json`. Serves `/limits` instantly with zero delay, and executes prompts via `/chat`.
- **Router** (`is_worker: false`, `is_router: true`):
  Acts as an intelligent reverse proxy. When receiving a prompt at `/router/chat`, it polls the `/limits` of all configured workers in parallel, checks remaining weekly and 5-hour quotas, and forwards the prompt to the worker with the highest remaining quota for the requested model group. If the picked worker refuses or no worker has quota, it automatically routes to the configured fallback API.
- **Hybrid** (`is_worker: true`, `is_router: true`):
  Acts simultaneously as a local worker and as a load-balancing router. The local `agy` automatically takes part in routing as one more worker named `local` (reached at `http://127.0.0.1:<port>` with this node's own `user`/`password`), so it needs no domain or Caddy vhost, and `workers` may even be empty. A `127.0.0.1`/`localhost` entry in `workers` pointing at this node is ignored as a duplicate. Do not list this node's own public domain in `workers`: it would be counted twice.

```
                    Client Application
                            │
                            │ HTTPS (HTTP Basic Auth)
                            ▼
                    Caddy Proxy (:443)
                            │
                            ▼
                  llm-router (Router mode)
                   ├── 1. Polls all workers concurrently (/limits)
                   ├── 2. Filters out exhausted quotas (weekly or 5h <= 0.001)
                   ├── 3. Selects best server (fewest calls in flight, then highest 5h quota)
                   └── 4. Proxies request to that one worker (refusal → fallback)
                            │
           ┌────────────────┴──────────────────────────┐
           │ (Normal Quota-Based Execution)            │ (Fallback if workers
           ▼                                           │  offline or exhausted)
┌───────────────────────────┐                          ▼
│ Worker 1 (llm1.example...)│               ┌──────────────────────────┐
│   └── Local agy CLI       │               │  OpenAI-Compatible API   │
│                           │               │  (OpenAI, Groq, vLLM)    │
│ Worker 2 (llm2.example...)│               └──────────────────────────┘
│   └── Local agy CLI       │
└───────────────────────────┘
```

---

## Features

- **Lightweight Dependencies**: Pure Python using only `Flask`, `Requests`, `PyYAML` and `jsonschema`. No Docker or compilation required.
- **Instant Limits Endpoint**: `/limits` is served straight from an in-memory cache. Quotas update automatically every 60 seconds in a background thread.
- **Model-Aware Quota Routing**: Automatically separates Gemini models and Claude/GPT models to route against the correct quota bucket.
- **One Worker Attempt per Call** (rotation mode: two, see "Rotation mode"): The call goes to exactly one worker. If it refuses (network error or timeout, HTTP 5xx, HTTP 429 quota exhaustion, or — for a request with `json_schema` — a 2xx answer without a `structured_output` that the schema accepts), the router goes straight to the fallback, or answers HTTP 502 with the worker's refusal when no fallback is configured; other workers are not tried. A worker attempt may last up to its timeout (600 s in practice) and refusals are about 1% of calls, so retrying on other workers cost the client minutes; the fallback is paid, but only for those refusals.
- **OpenAI-Compatible Fallback**: Automatically invokes an external API (OpenAI, OpenRouter, Groq, Together, or local vLLM) when all workers are offline or exhausted, or the picked worker refuses.
- **Reasoning Model Support**: Supports thinking/reasoning models (such as `o1`, `o3`, or custom reasoning models) with configurable `reasoning_effort` (`"low"`, `"medium"`, `"high"`), set in config only: a request's `effort` targets the agy model variant and is never carried over to the fallback model.
- **Universal Response Format**: Fallback responses are normalized to match the `agy` worker schema (`response`, `status`, `conversation_id`, `duration_seconds`, `usage.input_tokens`, `usage.output_tokens`, `usage.thinking_tokens`) while preserving standard OpenAI keys (`prompt_tokens`, `completion_tokens`) for complete dual compatibility.
- **Built-in CLI Validator**: Run `python3 check_config.py` to inspect syntax, credentials, and system environment with colored terminal output.
- **Hot Switches**: Every component (the node's agy, Codex and Claude backends, each remote worker, the paid fallback) has an `enabled` key in `config.yaml`; the service re-reads the file when it changes and switches without a restart, calls in flight are not dropped (see "Switching components off and on").
- **Production Ready**: Ships with an automated systemd installer and Caddy reverse proxy configurations.

---

## Requirements

- Python 3.10+
- `agy` CLI installed and logged in on worker servers
- (Optional) Caddy for automatic HTTPS and TLS certificates

---

## Quick Start

### 1. Clone repository
```bash
git clone https://github.com/pohape/llm-router.git ~/GitHub/llm-router
cd ~/GitHub/llm-router
```

### 2. Configure
Copy the example configuration:
```bash
cp config.example.yaml config.yaml
nano config.yaml
```

Verify your configuration and system environment:
```bash
python3 check_config.py
```

### 3. Install & Start with Systemd
Run the automated installer:
```bash
./install.sh
```

Start the service:
```bash
sudo systemctl start llm-router
sudo systemctl status llm-router
```

### 4. Setup Caddy (HTTPS)
Add a reverse proxy block to `/etc/caddy/Caddyfile`:
```caddyfile
llm1.example.com {
    reverse_proxy 127.0.0.1:8741
}
```
Reload Caddy:
```bash
sudo systemctl reload caddy
```

---

## Configuration Reference (`config.yaml`)

```yaml
# Role configuration (worker, router, or hybrid)
is_worker: false
is_router: true

# Default agy model for incoming prompts (required when is_router: true)
default_model: Gemini 4 Hydrogen (High)

# Server port and credentials
port: 8741
user: admin
password: your-secure-password

# Remote worker nodes (polled concurrently for quotas and load balancing); `enabled` switches one off and on
workers:
  - host: llm1.example.com
    user: admin
    password: worker1-password
    enabled: true

  - host: llm2.example.com
    user: admin
    password: worker2-password
    enabled: true

# Optional fallback provider (called when the picked worker refuses or no worker has quota)
fallback:
  enabled: true
  api_key: sk-your-openai-api-key
  base_url: https://api.openai.com/v1
  model: gpt-6-luna
  reasoning_effort: high
  timeout: 600   # high effort answers can take minutes (up to ~200 s observed)
```

### Configuration Options

| Parameter | Type | Required | Description |
|---|---|---|---|
| `is_worker` | `bool` | Yes | Enables local `agy` execution and `/limits` background caching. |
| `is_router` | `bool` | Yes | Enables `/router/status` and `/router/chat` load balancing. |
| `default_model` | `string` | Router | Default model used for `agy` routing when the client does not specify one. **Required** when `is_router: true`. |
| `port` | `int` | No | Local TCP port for Flask (default: `8741`). |
| `user` | `string` | Yes | HTTP Basic Auth username for this node. |
| `password` | `string` | Yes | HTTP Basic Auth password for this node. |
| `workers` | `list` | Router | List of worker objects with `host`, `user`, `password` and `enabled`. |
| `workers[].enabled` | `bool` | Yes | The worker's switch (see "Switching components off and on"). `false`: out of the ring, neither called nor polled. No default: an entry without it is a config error. |
| `agy` | `object` | Worker | This node's agy backend. **Required** when `is_worker: true`. |
| `agy.enabled` | `bool` | Yes* | The switch of the node's agy backend (`/limits`, `/chat`; worker `local` of a hybrid node). `false`: the endpoints answer HTTP 503, no `agy` process is started and the `agy` binary is not required (*if the `agy` block is present). |
| `fallback` | `object` | No | Optional external API fallback configuration. |
| `fallback.enabled` | `bool` | Yes* | The switch of the paid API (*if `fallback` block present). `false` is "no paid API at all": a call no worker can take fails as on a router without a `fallback` block. |
| `fallback.api_key` | `string` | Yes* | API key for OpenAI or any compatible provider. |
| `fallback.base_url` | `string` | No | Base API URL (default: `https://api.openai.com/v1`). |
| `fallback.model` | `string` | No | Fallback model name (default: `gpt-4o-mini`). |
| `fallback.reasoning_effort` | `string` | No | Reasoning depth for thinking models: `"low"`, `"medium"`, `"high"`. Omit for standard models. |
| `fallback.timeout` | `int` | No | HTTP request timeout in seconds, 1–900 (default: `120`). The fallback's own budget: it is not reduced by the request's `timeout` nor by the time spent on workers. |
| `fallback.max_tokens` | `int` | No | Maximum completion tokens. If omitted, uses model default. |
| `workers[].backend` | `string` | No | `agy` (default), `codex` or `claude`: which backend of that node the entry routes to (see "Codex backend", "Claude backend"). |
| `codex` | `object` | No | This node's Codex backend (worker side; see "Codex backend"). |
| `codex.enabled` | `bool` | Yes* | The switch of the Codex backend (*if the `codex` block is present). `false`: `/codex/*` answers HTTP 503, no `codex` process is started. |
| `codex.model` | `string` | Yes* | Codex model, e.g. `gpt-6-luna`. No default. |
| `codex.reasoning_effort` | `string` | Yes* | `low`, `medium`, `high` or `xhigh`. No default. |
| `codex.timeout` | `int` | Yes* | Seconds, 1–3600: upper bound of one `codex exec` run; the request's `timeout` may cut it shorter. |
| `rotation` | `object` | No | Router side; off when absent (see "Rotation mode"). |
| `rotation.enabled` | `bool` | Yes* | Turns rotation mode on: one ring over all workers (*if the `rotation` block is present). |
| `claude` | `object` | No | This node's Claude backend (worker side; see "Claude backend"). |
| `claude.enabled` | `bool` | Yes* | The switch of the Claude backend (*if the `claude` block is present). `false`: `/claude/*` answers HTTP 503, no `claude` process is started. |
| `claude.model` | `string` | Yes* | Passed to `--model` as is, e.g. `claude-haiku-5-5`. No default. |
| `claude.effort` | `string` | Yes* | `low`, `medium`, `high`, `xhigh` or `max`, passed to `--effort`. No default. |
| `claude.timeout` | `int` | Yes* | Seconds, 1–3600: upper bound of one `claude -p` run; the request's `timeout` may cut it shorter. |
| `interleave`, `priority`, `max_inflight` | — | Refused | Removed 23.12.2026 in favour of `rotation`: a config that still carries one (a `workers` entry's, `codex.` or `claude.max_inflight` included) is a config error naming the key. |
| `telegram_bot_token` | `string` | No | Router side: Bot API token (`<bot id>:<secret>`) for the alerts (see "Telegram alerts"). Both Telegram keys or neither. |
| `telegram_chat_id` | `int`/`string` | No | Router side: chat the alerts go to (an integer id or `@channel`). |
| `fallback.service_tier` | `string` | No | Sent verbatim as the request's `service_tier` (OpenAI: `"flex"` is half the price of the default tier, slower). Omit for providers without tiers. If the provider answers HTTP 429 with error code `flex_unavailable`, the router retries on the same tier after 30, 60, 120 and 240 s (±20 % jitter; a `retry-after-ms` / `Retry-After` header replaces the wait, `x-should-retry: false` stops the retries), then makes one call without `service_tier`, on the provider's default tier; any other 429 goes straight to that one default-tier call. `insufficient_quota` or "no credits remaining" fails the call at once, logs one ERROR line and sends one Telegram alert per router process. The tier actually served is returned in the response's `service_tier`. |

---

## API Endpoints

All endpoints except `/health` require HTTP Basic Authentication (`-u user:password`).

### 1. Health Check
`GET /health` (Public, no authentication required)
```bash
curl https://llm1.example.com/health
```
Response:
```json
{
  "status": "ok",
  "is_worker": true,
  "is_router": false,
  "components": [
    {"name": "local", "enabled": true},
    {"name": "local-codex", "enabled": false, "state": "off by config"}
  ]
}
```
Every instance lists its components and their switches as in force now (see "Switching components off and on"):

| key | meaning |
|---|---|
| `components` | every configured component in config order: the node's own backends (`local` = agy, `local-codex`, `local-claude`; the last two only with their block in the config), on a router each `workers` entry by its worker name and `fallback` (with a `fallback` block). `enabled` is the switch; a switched-off one also carries `"state": "off by config"` |
| `config_rejected` | present (and `true`) only while `config.yaml` on disk is not valid: the switches shown are those of the last valid file, the reason is one ERROR line in the log |
| `restart_pending` | present only when the file changes keys that need a restart: their names |

A router instance is the single source of truth about its workers and adds:

| key | meaning |
|---|---|
| `workers_in_cooldown` | workers left out of selection after a refusal (see "Refusal cooldown" below): `host`, `since`, `until`, `reason` (HTTP code plus up to 200 characters of the worker's error text) |
| `workers_exhausted` | workers whose account quota is used up (the refusal says `Individual quota reached` or `RESOURCE_EXHAUSTED`), left out of selection until the reset the refusal names (see "Quota exhaustion" below): `host`, `since`, `until`, `reason` as in `workers_in_cooldown`. Not a reason for `degraded`: nothing can be done but wait |
| `workers_offline` | workers whose `/limits` poll failed 3 times in a row (see "Background worker poll" below): `host`, `since` (the first failed poll of the streak), `reason` (HTTP code or network error, up to 200 characters) |
| `workers_total` | number of workers that are switched on, the node's own ones (`local`, `local-codex`, `local-claude`) in hybrid mode included |
| `last_poll` | end of the last completed background poll cycle, `null` before the first one |
| `fallback_only` | `true` when no worker can take a call: every switched-on worker is exhausted, in cooldown or offline (or all are switched off), so every call goes to the fallback (HTTP 503 without one) |
| `poller_stale` | present (and `true`) only when no poll cycle has completed for more than 5 minutes |
| `mode` | present only in rotation mode: `"rotation"` (see "Rotation mode") |

`status` is `degraded` when `workers_in_cooldown` or `workers_offline` is not empty, `poller_stale` is set or `fallback_only` is `true`; `workers_exhausted` alone keeps it `ok`. A worker that is switched off is in none of the three lists (its cooldown or exhaustion record is kept and shown again when it is switched on). The HTTP code stays 200. Times are UTC. Nothing from the config but worker host names is shown.
```json
{
  "status": "degraded",
  "is_worker": false,
  "is_router": true,
  "components": [
    {"name": "llm1.example.com", "enabled": true},
    {"name": "llm2.example.com", "enabled": true},
    {"name": "llm3.example.com", "enabled": true},
    {"name": "llm4.example.com", "enabled": true},
    {"name": "llm5.example.com", "enabled": false, "state": "off by config"},
    {"name": "fallback", "enabled": true}
  ],
  "workers_in_cooldown": [
    {
      "host": "llm2.example.com",
      "since": "2026-12-03T21:16:00Z",
      "until": "2026-12-03T21:31:00Z",
      "reason": "HTTP 502: error: Eligibility check failed: Your current account is not eligible for Antigravity."
    }
  ],
  "workers_exhausted": [
    {
      "host": "llm4.example.com",
      "since": "2026-12-03T20:00:00Z",
      "until": "2026-12-08T00:25:19Z",
      "reason": "HTTP 502: error: Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 100h25m19s."
    }
  ],
  "workers_offline": [
    {
      "host": "llm3.example.com",
      "since": "2026-12-03T21:10:00Z",
      "reason": "HTTPSConnectionPool(host='llm3.example.com', port=443): Max retries exceeded with url: /limits"
    }
  ],
  "workers_total": 4,
  "last_poll": "2026-12-03T21:20:00Z",
  "fallback_only": false
}
```
A worker-only instance returns just the three base keys and `components`.

---

### 2. Check Account Limits (Worker)
`GET /limits` (Basic Auth)
Returns quota statistics instantly from in-memory cache.
```bash
curl -u admin:password https://llm1.example.com/limits
```
Response:
```json
{
  "updated_at": 1730748193,
  "updated_at_iso": "2026-11-04T19:23:13+00:00",
  "groups": {
    "gemini": {
      "name": "Gemini Models",
      "weekly_remaining": 0.9842,
      "weekly_reset": "2026-11-11T10:38:40Z",
      "five_hour_remaining": 1.0,
      "five_hour_reset": "2026-11-05T00:23:13Z"
    },
    "claude_gpt": {
      "name": "Claude and GPT models",
      "weekly_remaining": 0.4891,
      "weekly_reset": "2026-11-11T10:33:57Z",
      "five_hour_remaining": 1.0,
      "five_hour_reset": "2026-11-05T00:23:13Z"
    }
  }
}
```

---

### 3. Run Prompt Directly on Worker
`POST /chat` (Basic Auth)
Executes `agy` locally and returns the parsed result. The `model` parameter is **strictly required**.
```bash
curl -X POST https://llm1.example.com/chat \
  -u admin:password \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain quantum superposition in two sentences",
    "model": "Gemini 4 Hydrogen (High)",
    "effort": "low",
    "timeout": 120
  }'
```
Response:
```json
{
  "conversation_id": "6363c808-fbfd-4536-a86f-f1c851fb017a",
  "status": "SUCCESS",
  "response": "Quantum superposition is...",
  "duration_seconds": 2.14,
  "usage": {
    "input_tokens": 120,
    "output_tokens": 45,
    "total_tokens": 165,
    "thinking_tokens": 30
  }
}
```

#### Tools are disabled
`agy` is an agent CLI: by default the model sees tools (terminal commands, file edits, search, MCP) and in headless mode a tool call that needs permission is auto-denied, leaving an empty `response` with `denied_actions`. The worker therefore never runs the default agent. It starts `agy` with `--agent` from the workspace `agy_workspace/`, whose custom agents (`agy_workspace/.agents/agents/*.md`, format: https://antigravity.google/docs/subagents) declare `tools: []`, `excludeDefaultComponents: true` and `inheritMcp: false`, so the model gets no tool at all and answers in text:

- `router-text` — every request without `json_schema`; no tools.
- `router-json` — requests with `json_schema`; its only tool is `finish`, through which `agy --json-schema` returns the structured output.

This is not configurable. `--dangerously-skip-permissions` is never passed.

#### Prompt caching of the paid fallback (`prompt_cache_key`)
OpenAI caches an identical prompt PREFIX of at least 1024 tokens automatically; cached input is billed at a tenth of the input price. A client gets hits by putting the part of its prompt that is the same across calls first. A worker out until a named quota reset whose own `/limits` still reports quota left (agy refused "Individual quota reached … Resets in 145h" while its limits showed 100 %) gets one ordinary call per hour as a probe, like the Claude reset probe; an answer returns it to selection. Optional `prompt_cache_key` (non-empty string) is sent verbatim as OpenAI's `prompt_cache_key`, which routes calls with the same key to the same cache; workers ignore it. Every paid call logs one INFO line `Fallback API usage:` with the served model and `service_tier`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens` and `cost_usd`, computed from `PRICES_PER_1M` in `fallback.py` (the one place prices live; a model or tier missing there logs `cost_usd=unknown`).

#### Structured output (`json_schema`)
Optional `json_schema` (a JSON object whose root has `"type": "object"`) is passed to `agy --json-schema`. The validated result arrives in the `structured_output` field (`response` carries the same JSON as text). Other schemas are refused with HTTP 400. When agy ends such a run without invoking the model (status `SUCCESS`, no `structured_output`, `usage.input_tokens` 0, or without a token count the stderr warning `run ended with no output`), the worker repeats the same agy call once within the request's remaining `timeout` and logs the empty run at WARNING with `retry=1`; a second empty run is returned as is. The router forwards the field to workers unchanged and refuses with HTTP 400 a schema that is not valid JSON Schema (draft 2020-12) or has a `$ref` that does not resolve inside the schema. A worker's 2xx answer counts only if it carries a `structured_output` valid against the schema; otherwise (status `SUCCESS` without the field included) the router logs one line with the worker, its status and the reason, and goes to the fallback (HTTP 502 without one). The OpenAI-compatible fallback sends it as Chat Completions structured output (`response_format: {"type": "json_schema", "json_schema": {"name", "schema", "strict"}}`), always with `strict: true`, so the answer is guaranteed to match the schema; therefore the router refuses with HTTP 400 any schema in which some object does not set `additionalProperties: false` or does not list all its properties in `required` (OpenAI's strict-mode requirement); the parsed object comes back in `structured_output` the same way, and an answer that is not a JSON object is an error (HTTP 502).
```bash
curl -X POST https://llm1.example.com/chat -u admin:password -H "Content-Type: application/json" \
  -d '{"prompt": "Suggest two MA configs", "model": "Gemini 4 Hydrogen (Low)",
       "json_schema": {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"]}}'
```

---

### 4. Router Status
`GET /router/status` (Basic Auth)
Polls all configured workers concurrently and returns live connectivity, quota breakdown, and fallback status.
```bash
curl -u admin:password https://llm-router.example.com/router/status
```
Response:
```json
{
  "total_workers": 2,
  "online_workers": 2,
  "default_model": "Gemini 4 Hydrogen (High)",
  "fallback_configured": true,
  "fallback_model": "gpt-4o-mini",
  "fallback_reasoning_effort": "medium",
  "workers": [
    {
      "host": "llm1.example.com",
      "online": true,
      "status_code": 200,
      "error": null,
      "quotas": {
        "gemini": {
          "weekly_remaining": 0.9842,
          "five_hour_remaining": 1.0
        },
        "claude_gpt": {
          "weekly_remaining": 0.4891,
          "five_hour_remaining": 0.85
        }
      }
    }
  ]
}
```

---

### 5. Router Load-Balanced Prompt
`POST /router/chat` (Basic Auth)
Automatically selects the optimal worker with the highest remaining quota for the requested model group. If the `model` field is omitted from the request body, the router automatically resolves it to the configured `default_model` before forwarding to workers. If the picked worker refuses or no worker has quota, falls back automatically to the external API.

```bash
curl -X POST https://llm-router.example.com/router/chat \
  -u admin:password \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a short haiku about routers",
    "model": "Gemini 4 Hydrogen (High)",
    "effort": "medium"
  }'
```

#### Successful Response from Worker:
Response headers include diagnostic routing metadata:
- `X-Routed-Worker: llm2.example.com`
- `X-Routed-Model-Group: gemini`
- `X-Routed-5h-Remaining: 0.9500`

Body:
```json
{
  "conversation_id": "fab7fa21-8768-4766-a5a8-e6a48c90ebb6",
  "status": "SUCCESS",
  "response": "Packets find their way,\nThrough the wires and wireless skies,\nGuiding every bit.\n",
  "duration_seconds": 2.49,
  "usage": {
    "input_tokens": 6918,
    "output_tokens": 84,
    "total_tokens": 7002,
    "thinking_tokens": 82
  }
}
```

#### Successful Response via Fallback (Workers Offline or Depleted):
Response headers indicate fallback routing:
- `X-Routed-Worker: openai-fallback`
- `X-Routed-Model-Group: fallback`

Body (normalized universal schema):
```json
{
  "status": "SUCCESS",
  "response": "Silent pathways guide,\nPackets dance from node to node,\nWorld connected now.",
  "conversation_id": "chatcmpl-EgeM1WnFIAjDJMFA7dpEW46oB8bie",
  "duration_seconds": 1.98,
  "model": "gpt-4o-mini",
  "source": "openai-fallback",
  "usage": {
    "input_tokens": 15,
    "output_tokens": 68,
    "total_tokens": 83,
    "thinking_tokens": 53,
    "prompt_tokens": 15,
    "completion_tokens": 68
  }
}
```

---

## Routing & Quota Algorithm

When a request arrives at `/router/chat`:

1. **Model Group Identification**:
   - Models beginning with `gemini` map to the `Gemini Models` bucket.
   - Claude and all other models map to the `Claude and GPT models` bucket.
2. **Parallel Quota Query**:
   The router queries `/limits` across all configured workers simultaneously with a 4-second timeout.
3. **Hard Filter**:
   Any worker with a weekly quota remaining fraction `<= 0.001` (0%) is excluded.
4. **Ranking & Load Distribution**:
   Quotas reach the router with a delay, so ranking by quota alone sends concurrent calls to the same worker. The router process therefore keeps, in memory and under one lock, the number of calls in flight per worker. Among eligible workers it picks by: fewer calls in flight → higher 5-hour quota (1% tiers) → random. The in-flight count is released when the call ends, whatever the outcome (success, error, timeout). Nothing is stored on disk: after a restart the counters start empty.
5. **Execution**:
   The router forwards the call to the picked worker, once. A connection failure, network timeout, HTTP 5xx server error, HTTP 429 quota error or an unusable `json_schema` answer is a refusal: no other worker is tried.
   **Refusal cooldown**: a worker that refused with HTTP 5xx, HTTP 429 or a connection failure is left out of selection for 15 minutes (`REFUSAL_COOLDOWN_SECONDS` in `router.py`), with the time and the reason kept in the router's memory. Reason: a worker whose account is blocked (agy `Eligibility check failed`) answers `/limits` normally and keeps the highest 5-hour quota because it spends none, so it would be picked for nearly every call and each would go to the paid fallback. After 15 minutes the worker is eligible again; a new refusal starts a new cooldown, any 2xx answer clears the record. A read timeout and an unusable `json_schema` answer start no cooldown: they depend on the request, not on the worker's health. If every otherwise eligible worker is in cooldown, the request goes to the fallback (HTTP 503 without one) as when no worker is available. A restart of the router clears all cooldowns.
   **Quota exhaustion**: a refusal (HTTP 5xx or 429) whose text contains `Individual quota reached` or `RESOURCE_EXHAUSTED` leaves the worker out of selection until the reset time the text names (`Resets in 100h25m19s`; any of the `d`/`h`/`m`/`s` parts may be missing, capped at 7 days), not for 15 minutes; a text with no parsable reset time gives 1 hour (`QUOTA_EXHAUSTED_DEFAULT_SECONDS`), and the log says so. Reason: an account whose quota is used up for days would otherwise take a probe call (and a paid fallback) every 15 minutes and flip `/health` between `ok` and `degraded` each time. Such a worker is listed in `workers_exhausted` and does not make `/health` degraded; only `fallback_only` (no worker left at all) does. The worker's `/limits` keeps reporting 5-hour quota while the account refuses, so neither selection nor the background poll can tell it recovered: the record ends at the reset time, on a 2xx answer, or with a restart of the router (after which the first call to that worker refuses once and the record is made again).
   **Background worker poll**: a router process also polls every worker's `/limits` every 60 seconds in a daemon thread (`WORKER_POLL_INTERVAL_SECONDS`, the same call and 4-second timeout as step 2; in hybrid mode the node's own worker is polled over loopback like the rest). The result feeds only `/health`: a worker is listed in `workers_offline` after 3 failed polls in a row (`WORKER_OFFLINE_AFTER_FAILED_POLLS`) and leaves the list on the first successful poll; only these two changes are logged. Selection does not read it — each request still polls the workers itself, because it needs quotas fresher than a minute. An exception in a cycle is logged and the thread goes on; if no cycle completes for 5 minutes (`POLLER_STALE_SECONDS`), `/health` reports `degraded` with `poller_stale`.
6. **OpenAI-Compatible Fallback**:
   If no workers have sufficient weekly quota, all workers are offline, or the picked worker refuses, the router transparently executes the prompt via the configured fallback API provider. Without a fallback the answer is HTTP 503 (no worker available) or HTTP 502 with the worker's refusal in `worker_error`. The fallback uses `fallback.reasoning_effort` and `fallback.timeout` from config, whatever the request says.
   **Telegram alerts** (`alerts.py`; with `telegram_bot_token` and `telegram_chat_id` set, else only logged as `ALERT`): (a) a refusal whose text says agy does not know the model (`invalid model selection ... is not recognized as a known model`) is told once per worker and model name, with the rejection text (credential-looking strings cut out) and the hint to run `agy models` on the node and set the stable model code in `default_model`; the worker still gets the ordinary 15-minute cooldown, and its repeats are not told again. (b) A call that goes to the paid fallback because no worker can take one (all offline, without quota, exhausted or in cooldown) is told once, with each worker's state. Reason: on 19.12.2026 agy 1.6.1 renamed the model's display name, every call failed for over an hour and drained the fallback's balance without anyone being told. A worker's 2xx answer re-arms its model alerts and the fallback alert; a restart of the router re-arms both. Messages are sent from a daemon thread, so a slow Telegram never delays a call.
7. **Time budget**:
   The request's `timeout` (default `300` s) bounds the worker attempt. The fallback then gets `fallback.timeout` in full. Worst case of one `/router/chat` call: `4 s (limits poll) + timeout + fallback.timeout`; with `timeout: 600` and `fallback.timeout: 600` that is 4 + 600 + 600 = 1204 s. In rotation mode a refused call is retried on one more worker: `4 s + 2 × timeout + fallback.timeout`, 4 + 1200 + 600 = 1804 s with the same values. A client's HTTP timeout must be at least that sum.

---

## Codex backend (ChatGPT subscription)

A worker node can offer a second backend next to agy: the Codex CLI (`codex exec`) logged in with a ChatGPT
subscription. It is enabled by the node's own `codex` section (`codex.enabled`, switched without a restart; without
the section or while it is off the endpoints answer HTTP 503) and mounted under `/codex`:

| endpoint | same contract as |
|---|---|
| `GET /codex/limits` | `/limits`, with one quota group `codex` |
| `POST /codex/chat` | `/chat`; the answer has the agy shape (`status`, `response`, `structured_output`, `conversation_id`, `duration_seconds`, `usage.input_tokens` / `output_tokens` / `total_tokens` / `thinking_tokens` / `cache_read_tokens`) plus `model` (the Codex model that answered) |

In hybrid mode the router gets the node's Codex as one more worker named `local-codex` (loopback, the node's own
credentials), next to `local`. A remote Codex node is listed in `workers` with `backend: codex`; the router calls
its `/codex/limits` and `/codex/chat` and names it `codex@<host>` (in selection, cooldowns, `/health` and
`X-Routed-Worker`), so the same host can also be listed as an agy worker. A Codex answer comes back with
`X-Routed-Worker: local-codex` (or `codex@<host>`), `X-Routed-Model-Group: codex` and `"model": "gpt-6-luna"` in the
body. The client's request `model` and `effort` are ignored on a Codex node: model and reasoning effort come only
from `codex.model` / `codex.reasoning_effort`. The run's time limit is the smaller of the request's `timeout` and
`codex.timeout`.

### The command
```
codex exec --json --ephemeral --skip-git-repo-check --ignore-user-config --ignore-rules \
  -s read-only -C <repo>/codex_workspace -m <codex.model> \
  -c model_reasoning_effort="<codex.reasoning_effort>" -c web_search="disabled" \
  -c model_instructions_file="<repo>/codex_instructions.md" \
  --disable shell_tool --disable unified_exec --disable code_mode_host --disable multi_agent --disable apps \
  --disable plugins --disable image_generation --disable view_image --disable browser_use --disable computer_use \
  --disable in_app_browser --disable goals --disable sleep_tool --disable skill_search --disable tool_suggest \
  --disable hooks --output-schema <temp schema file> -
```
- The prompt goes to stdin (`-`), so its size is not limited by argv; stdin must be given, `codex exec` otherwise
  waits for it.
- `--ignore-user-config`: the owner's `~/.codex/config.toml` (default model, MCP servers, features) is not loaded;
  only the login (`~/.codex/auth.json`) is used. Nothing is written to the global config.
- No tools: the read-only sandbox, web search off and every tool feature disabled. A probe that asked the model to
  run `ls /` got an answer without any command run. With code mode's host disabled Codex logs one `error` item
  ("Code Mode is unavailable ... will fail closed"); it is not a failure of the call.
- `codex_instructions.md` replaces Codex's built-in coding-agent instructions with three lines ("answer directly, no
  tools, the final message is exactly one JSON object matching the schema"). Measured on a real 33 KB leaf prompt:
  21 364 input tokens, against 21 388 for the same prompt on agy; with the default instructions a 30-character prompt
  cost 15 115 input tokens. It also makes the call closer to the paid fallback, which sends the bare prompt.
- The working root `codex_workspace/` is an empty directory created at the first call (git-ignored). The schema file
  lives in a private temporary directory removed after the run.

### Output parsing
`--json` prints one JSON event per line:
```
{"type":"thread.started","thread_id":"01a2475b-..."}
{"type":"turn.started"}
{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"{\"answer\":\"pong\",\"n\":7}"}}
{"type":"turn.completed","usage":{"input_tokens":15115,"cached_input_tokens":0,"output_tokens":35,"reasoning_output_tokens":14}}
```
and on failure `{"type":"error","message":"..."}` lines and `{"type":"turn.failed","error":{"message":"..."}}`
(exit code 1). The last `agent_message` is the answer; with a `json_schema` it is parsed into `structured_output`.

| outcome | worker answer | what the router does (as for agy) |
|---|---|---|
| success | HTTP 200, `structured_output` | returns it |
| empty or non-JSON final message | HTTP 200, `status: SUCCESS`, no `structured_output` | refusal without cooldown |
| usage limit (`usage limit`, `usage_limit_reached`) | HTTP 429, `RESOURCE_EXHAUSTED: ... Resets in <N>s.` (N from the last usage read) | out of selection until the reset |
| auth expired (`401 Unauthorized`, not logged in) | HTTP 502 `codex auth error: ...` | 15-minute cooldown |
| other CLI failure | HTTP 502 | 15-minute cooldown |
| timeout | HTTP 504 | 15-minute cooldown |

The worker puts codex's failure text into `details.error` (not `details.stderr`, which is log noise), so the
cooldown reason in `/health` shows why.

### Quota polling
`codex exec --json` carries no rate-limit snapshot (checked with codex-cli 0.172.0). The CLI's app-server, however,
answers the JSON-RPC request `account/rateLimits/read`, which reads the account's usage from the backend without a
model call and so costs no quota. Every 60 seconds the worker starts `codex app-server` (stdio), sends `initialize`,
`initialized` and that request, reads the answer (0.5–11 s) and stops the process. The answer:
```json
{"rateLimits": {"primary":   {"usedPercent": 0,  "windowDurationMins": 300,   "resetsAt": 1796511293},
                "secondary": {"usedPercent": 67, "windowDurationMins": 10080, "resetsAt": 1796908395},
                "rateLimitReachedType": null, "planType": "plus"},
 "ordinaryUsageAllowed": true}
```
becomes `/codex/limits` → `groups.codex`: `five_hour_remaining` / `weekly_remaining` = `1 - usedPercent/100` of the
5-hour and the weekly window, their reset times, `limit_reached`. `rateLimitReachedType` set or
`ordinaryUsageAllowed: false` sets `five_hour_remaining` to 0. The result is cached in memory and in
`data/codex_limits.json`; the account id of the answer is not kept. The router skips a Codex worker whose 5-hour or
weekly remaining is 0, exactly as an agy worker; a refusal for the usage limit keeps it out until the reset
whatever the poll says. After such a refusal the worker re-reads the usage at once.

**Shared quota.** The login, and so the quota, is shared with every interactive Codex session on the same account.
The router does not use a separate `CODEX_HOME`: that would need a copy of `auth.json`, and two copies of a
refresh token that rotates on use log each other out. `--ignore-user-config` already keeps the owner's settings out
of the router's runs; the remaining cost is that the router's calls spend the same 5-hour and weekly limits.

## Claude backend (claude.ai subscription)

A worker node can offer a third backend next to agy and Codex: the Claude Code CLI (`claude -p`) logged in with a
claude.ai subscription (OAuth). It is enabled by the node's own `claude` section (`claude.enabled`, switched without
a restart; without the section or while it is off the endpoints answer HTTP 503) and mounted under `/claude`:

| endpoint | same contract as |
|---|---|
| `GET /claude/limits` | `/codex/limits`, with one quota group `claude`; always HTTP 200 |
| `POST /claude/chat` | `/codex/chat`; the same answer keys (`status`, `response`, `structured_output`, `conversation_id`, `duration_seconds`, `model`, `usage.input_tokens` / `output_tokens` / `total_tokens` / `thinking_tokens` / `cache_read_tokens`) |

In hybrid mode the router gets the node's Claude as one more worker named `local-claude` (loopback, the node's own
credentials). A remote Claude node is listed in `workers` with `backend: claude`; the router calls its
`/claude/limits` and `/claude/chat` and names it `claude@<host>`. A Claude answer comes back with
`X-Routed-Worker: local-claude` (or `claude@<host>`), `X-Routed-Model-Group: claude` and the answering model in
`model`. The request's `model` and `effort` are ignored on a Claude node: both come only from `claude.model` /
`claude.effort`. The run's time limit is the smaller of the request's `timeout` and `claude.timeout`.
A Claude worker takes part in both selections: the ordinary one and the rotation ring.

### The command
```
claude -p --model <claude.model> --effort <claude.effort> --output-format stream-json --verbose \
  [--json-schema '<the request's json_schema as one JSON string>'] \
  --tools "" --strict-mcp-config --setting-sources "" --no-session-persistence --disable-slash-commands \
  --system-prompt "<CLAUDE_SYSTEM_PROMPT of claude_executor.py: answer only>"
```
- The prompt goes to stdin. The working root is `claude_workspace/`, an empty directory created at the first call
  (git-ignored).
- No tools, no MCP servers, no user/project settings, no session files, no skills; the system prompt replaces Claude
  Code's own (a 52-character prompt with a schema cost 1 200 input tokens on Haiku).
- Environment: the service's own, minus `ANTHROPIC_API_KEY` (with it the CLI bills an API key instead of the
  subscription), plus `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` and `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`.
- **No `--bare`**: it refuses the OAuth login, and the subscription has no other.

### Output parsing
`--output-format stream-json` prints one JSON event per line. Two are read: the last `rate_limit_event` and the
final `result` (Claude Code 2.1.348):
```
{"type":"rate_limit_event","rate_limit_info":{"status":"allowed_warning","resetsAt":1798128000,"rateLimitType":"seven_day","utilization":0.89,
  "unifiedWindows":{"five_hour":{"utilization":0.19,"resetsAt":1798000200,"status":"allowed"},
                    "seven_day":{"utilization":0.89,"resetsAt":1798128000,"status":"allowed_warning"}}}}
{"type":"result","subtype":"success","is_error":false,"result":"{\"answer\":\"pong\"}","structured_output":{"answer":"pong"},
  "session_id":"...","usage":{"input_tokens":2,"cache_creation_input_tokens":1198,"cache_read_input_tokens":0,"output_tokens":53,
  "output_tokens_details":{"thinking_tokens":0}},"modelUsage":{"claude-haiku-5-5":{...}}}
```
`usage.input_tokens` of the answer is input + cache creation + cache read; `cache_read_tokens` is the cache read;
`model` is the key of `modelUsage` (with several, the one with the most output tokens).

| outcome | worker answer | what the router does (as for Codex) |
|---|---|---|
| success | HTTP 200, `structured_output` | returns it |
| no JSON object for a `json_schema` request (also result subtype `error_max_structured_output_retries`) | HTTP 200, `status: SUCCESS`, no `structured_output` | refusal without cooldown |
| usage limit: the run failed and a window is `rejected` or at utilization ≥ 1 | HTTP 429, `RESOURCE_EXHAUSTED: ... Resets in <N>s.` (N from that window's `resetsAt`) | out of selection until the reset |
| `is_error`, another result subtype, non-zero exit, no `result` event | HTTP 502, the text in `details.error` | 15-minute cooldown |
| timeout (the process is killed) | HTTP 504 | 15-minute cooldown |

Only `allowed` and `allowed_warning` runs were seen on a real account; the `rejected` shape and the
`error_max_structured_output_retries` subtype follow the CLI's documentation and are covered by fakes only.

### Limits come only from runs
The CLI has no usage query that costs no quota, so there is no background polling. `ClaudeLimitsTracker` takes
the rate-limit event of every run, successful or failed, and keeps the windows in memory and in
`data/claude_limits.json`. `/claude/limits` → `groups.claude`:

| key | value |
|---|---|
| `weekly_remaining`, `five_hour_remaining` | `max(0, 1 - utilization)` of the window; 0 while the window is `rejected` |
| `weekly_utilization`, `five_hour_utilization` | the window's utilization as the CLI reported it |
| `weekly_reset`, `weekly_reset_ts`, `five_hour_reset`, `five_hour_reset_ts` | the window's `resetsAt` (ISO UTC and UNIX seconds) |
| `limit_reached` | a window is `rejected` and has not reset yet |
| `known` | `false` until the first run: both windows then count as unused, and that run teaches the tracker |

A window whose reset time has passed counts as unused (utilization 0) until the next run reports it again. A
window the event does not describe keeps its last record; `unifiedWindows` lacking one, the event's top-level
`rateLimitType` / `utilization` / `resetsAt` describe the window they name. The router skips a Claude worker whose
weekly or 5-hour remaining is 0, exactly as any other worker.

**Reset probe.** A limit may be reset before its recorded time (23.12.2026: the weekly window was reset by hand on
Anthropic's side, and the router kept skipping `local-claude` for over an hour, because an exhausted worker gets no
run and so no new numbers). While a Claude worker (`local-claude` or `claude@<host>`) is out for its quota — a
window at 0 remaining, or "out until the reset" after a usage-limit refusal — the router sends it one ordinary
request per 30 minutes (`RESET_PROBE_INTERVAL_SECONDS` in `router.py`) before the usual pick; the interval runs
from the first request that saw the worker exhausted, then from each probe, in the router's memory. Answered: the
request is served by that worker, its tracker has the run's fresh numbers (a window still recorded `rejected` after
an answered run is dropped) and the worker is back in selection; the log says `answered the probe`. Refused: the
request goes on to the usual pick as if the worker had not been tried — no attempt is spent, so the refusal alone
never sends the request to the paid fallback, and no cooldown or reset record is made or moved; the log says
`refused the probe`. The cost is that one request per interval waits for the refused run first. Codex and agy
workers are not probed (`RESET_PROBE_BACKENDS`): Codex reads its usage in the background, agy's quota has no manual
reset; their "out until the reset" records end at the reset time as before.

**Shared quota.** The login, and so both windows, are shared with every interactive Claude Code session on the same
account. The tracker sees their usage only through its own runs: between two runs the numbers may be stale, and a
run sent on stale numbers is refused once with HTTP 429, which keeps the worker out until the reset.

## Rotation mode

`rotation.enabled: true` (router side, off by default; when off, selection is exactly the ordinary one) sends every
`/router/chat` call to the next worker of one ring:
```yaml
rotation:
  enabled: true
```
- The ring holds every worker that is switched on, of every backend (agy, Claude, Codex), in config order; on a
  hybrid node its own targets come first: `local`, `local-codex`, `local-claude`, then the `workers` list. A
  worker switched off or on in `config.yaml` leaves or joins the ring without a restart; what the pointer does
  then is in "Switching components off and on". `rotation.enabled` itself is applied hot too, and the pointer
  is kept while the mode is off.
- A call takes the first worker, starting at the ring's pointer, that can take it: online, quota left (the
  ordinary rule), not in refusal cooldown, not out until a quota reset. The pointer moves just past it. A worker
  that cannot take the call is skipped and keeps its place: when it is back the pointer reaches it on its next
  pass, so there is no gap and no burst of catch-up calls.
- One pointer, changed under the same lock as the in-flight counts: concurrent calls never take the same turn.
  Nothing is capped and no call waits: 8 simultaneous calls with one eligible worker all go to that worker at once.
- **Refusal:** the refusing worker is treated as in the ordinary selection (15-minute cooldown, or out until the
  quota reset; nothing for a read timeout or an unusable answer), and the call is retried ONCE on the next worker of
  the ring, the refused one excluded (`ROTATION_ATTEMPTS = 2`). A second refusal goes to the fallback, or HTTP 502
  with the refusal when none is configured.
- The paid fallback is never part of the ring: it is used when no worker can take the call (HTTP 503 without a
  fallback) or after the two refusals.
- A request that names a `model` keeps the ring. The model decides only which quota group of an agy worker counts
  (`gemini*` → Gemini, anything else → Claude and GPT) and is forwarded as is; Codex and Claude workers stay in the
  ring on their own quota and answer with their configured model, whatever the request names.
- `/health` and `/router/status` carry `"mode": "rotation"`. The pointer lives in memory: a restart of the router
  starts again at the first worker. Cooldowns and quota-exhaustion records are in memory too, as before.

History: until 23.12.2026 there was an interleave mode (every N-th call a Codex turn, `interleave.codex_every`) with
per-worker caps (`max_inflight`) and a wait for a free slot. They were removed because a cap below the client's
concurrency either sent the overflow to the paid fallback or made it wait, and the client's own pool already
bounds the load. A config that still carries `interleave`, `priority` or a `max_inflight` is refused.

---

## Switching components off and on (no restart)

Every component of the router has the same switch, the boolean key `enabled`, and `config.yaml` is the only
place it lives in:

| component | name in `/health` and the log | switch |
|---|---|---|
| this node's agy backend | `local` | `agy.enabled` |
| this node's Codex backend | `local-codex` | `codex.enabled` |
| this node's Claude backend | `local-claude` | `claude.enabled` |
| a remote worker | its worker name (`llm1.example.com`, `codex@llm1.example.com`, `claude@...`) | `enabled` of its `workers` entry |
| the paid API | `fallback` | `fallback.enabled` |

`agy.enabled` (on a worker) and the `enabled` of every `workers` entry are required: a file without one is a
config error, nothing is assumed. `codex`, `claude` and `fallback` are optional blocks, each with its `enabled`.

**To switch a component, edit the key and save the file. The service is not restarted.** It looks at the file
(one `stat` call) at most once a second, on the request path and before every background poll cycle of the
router; there is no extra endpoint and no second place where a switch is stored. A new version of the file is
read and validated exactly as `check_config.py` validates it:

- **valid**: it is in force for the next routing decision. Calls in flight end where they are, on the
  configuration they began with (a call being answered by a worker that is switched off meanwhile returns its
  answer; its retry and its fallback are those of the configuration it began with). The log gets one line per
  changed component, whatever the traffic: `Component local-codex switched off by config` / `switched on by
  config` (`added by config` / `removed by config` for an entry or block that appears or disappears), and one
  line naming the changed keys (names only, never values).
- **not valid** (YAML error, a failed check, a deleted file): the configuration in force stays as it was, and
  the log gets ONE line `ERROR ... config.yaml changed but is not valid, the configuration in force stays as it
  was: <reason>`. That version of the file is not read again; the next line comes with the next change of the
  file. `/health` carries `"config_rejected": true` until a valid file is saved.

```bash
venv/bin/python check_config.py     # before saving a larger edit: the same validation the reload runs
curl -s localhost:8741/health       # every component with its switch, as in force now
```

**What is applied hot and what needs a restart.**

| keys | on a change of `config.yaml` |
|---|---|
| every `enabled` (`agy`, `codex`, `claude`, each `workers` entry, `fallback`, `rotation`) | hot |
| `codex.model`, `codex.reasoning_effort`, `codex.timeout`; `claude.model`, `claude.effort`, `claude.timeout` | hot: the next run of the backend |
| every `fallback.*` key | hot: the next call that goes to the paid API |
| the `workers` list: an entry added, removed, reordered, its `host`, `user`, `password`, `backend` | hot |
| `default_model`, `telegram_bot_token`, `telegram_chat_id`; a `codex`, `claude` or `fallback` block added or removed | hot |
| `is_worker`, `is_router`, `port`, `user`, `password` | **restart**. The value read at startup stays in force and the log gets `WARNING ... config.yaml: 'port' changed, takes effect after restart; the value read at startup stays in force` at every reload of a file that differs in that key from the running process; `/health` lists the keys in `restart_pending`. Everything else of the same edit is applied hot. A file that is valid only together with such a change (a router turned into a worker-only node with the router's keys removed) is refused as a whole until the restart, with one ERROR line saying so |

**A switched-off component:**

- a worker (the node's own backend or a `workers` entry) is not in the rotation ring, takes no call and is not
  polled, neither by a request nor by the background poll; `/health` counts it in none of `workers_total`,
  `workers_offline`, `workers_in_cooldown`, `workers_exhausted`;
- the endpoints of a node's own switched-off backend (`/limits`, `/chat`; `/codex/*`; `/claude/*`) answer HTTP
  503 `The <backend> backend is switched off by config (<backend>.enabled)`. Its limits thread is stopped, so no
  process of that CLI is started at all, and for a switched-off backend its binary is not required. All three
  sets of endpoints are mounted on every worker node, whatever the config says, so a `codex` or `claude` block
  added later comes up without a restart;
- `fallback.enabled: false` is "no paid API at all": a call that no worker can take fails with the errors of a
  router without a `fallback` block, HTTP 503 `No available workers with sufficient quota`, or HTTP 502 with the
  worker's refusal after the refusals;
- with every worker switched off the router has `fallback_only: true` (`degraded`): calls go to the paid API, or
  fail with HTTP 503 when it is off too.

**What a switch does not lose.** Everything known about a worker's quota is kept across switching it off and
on: the router's records (out until the reset at ..., a refusal cooldown, the alert latches) are keyed by the
worker's name and are not touched by a reload, so a worker that was out until 14:00 is still out until 14:00
after it is switched on again; a node's limits (`data/limits.json`, `data/codex_limits.json`,
`data/claude_limits.json` and the tracker in memory) stay as last read and the limits thread starts again at the
switch-on (agy: the first new read comes within 60 seconds).

**The rotation pointer** when the ring's members change: the pointer stays on the worker whose turn was next;
if that worker left the ring, the turn goes to the first worker after it, in the old order, that is still a
member. A worker that joins takes its place in config order and gets its call when the pointer reaches that
place. So no worker that stays is skipped or served twice, and a worker switched on gets no catch-up calls.
Example with the ring `local, local-codex, local-claude, w1, w2` after the calls `local, local-codex`:
`local-codex` is switched off, the next calls are `local-claude, w1, w2, local, local-claude, ...`.

A router keeps routing to a remote worker until that worker's own `workers` entry is switched off on the router.
When a remote NODE switches a backend off in its own config, the router sees `/limits` answer HTTP 503 and
treats the worker as offline (skipped; listed in `workers_offline` after three polls), like a node that is down.

**A call on its way to a backend at the moment of its switch-off.** The HTTP 503 of a switched-off backend
carries `"switched_off": true`. A router that gets it from `/chat` (the node took the switch after the router
polled it; on a hybrid node, the reload came while the call was on its way to the node's own backend) does not
count it as a refusal: the worker gets no cooldown, the call picks another worker at once and the attempt is not
spent (rotation mode keeps both of its attempts, the ordinary selection its one). Only when no other worker can
take the call does it go on to the fallback, or fail with HTTP 502. A call that the backend has begun to run
before the switch runs to its end.

---

## Testing

Run the comprehensive test suite (295 standard library unittest tests covering the hot switches and the config reload, the Codex and Claude backends, rotation mode, Telegram alerts, YAML configuration parsing, quota tracking, worker ranking, refusal handling, fallback mocking, and Unicode safety):

```bash
venv/bin/python test_all.py -v
```

Validate your live configuration at any time:
```bash
venv/bin/python check_config.py
```

---

## Updating

To pull the latest updates and restart the service (new CODE needs the restart; a change of `config.yaml`
does not, see "Switching components off and on"):

```bash
cd ~/GitHub/llm-router
git pull
venv/bin/pip install -r requirements.txt
venv/bin/python check_config.py     # must end with "Configuration is VALID" before the restart
sudo systemctl restart llm-router
```

Since the version with hot switches two keys are required and a `config.yaml` written before it does not load
without them (`check_config.py` names each missing one): on every node with `is_worker: true`
```yaml
agy:
  enabled: true
```
and `enabled: true` in every entry of `workers` on a router. Both may be added before the update: the older
version ignores them.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## IPv4 only for agy ("User location is not supported")

Google decides the caller's country from the source IP with its own geolocation, and for some datacenter IPv6
ranges it is wrong: on OVH hosts in Germany and France the IPv6 address was seen as RU and IR, so every model call
failed with `FAILED_PRECONDITION: User location is not supported` while `/limits` still worked (the quota endpoint
does not check the country). The same hosts are located correctly over IPv4. The worker therefore always starts agy
with `GODEBUG=netdns=cgo` (agy is a Go binary; use the glibc resolver) and `RES_OPTIONS=no-aaaa` (glibc >= 2.36
returns no IPv6 addresses), so agy connects over IPv4 only on every host, however the service is started
(`executor.py`, `AGY_IPV4_ONLY_ENV`). Only the agy child process is affected; the router itself and the rest of the
host keep IPv6. An IPv6-only host cannot run agy this way. Reports of the
same failure: https://discuss.ai.google.dev/t/gemini-models-fail-with-user-location-is-not-supported/176552
