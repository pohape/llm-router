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
- **One Worker Attempt per Call** (interleave mode: two, see "Interleave mode"): The call goes to exactly one worker. If it refuses (network error or timeout, HTTP 5xx, HTTP 429 quota exhaustion, or — for a request with `json_schema` — a 2xx answer without a `structured_output` that the schema accepts), the router goes straight to the fallback, or answers HTTP 502 with the worker's refusal when no fallback is configured; other workers are not tried. A worker attempt may last up to its timeout (600 s in practice) and refusals are about 1% of calls, so retrying on other workers cost the client minutes; the fallback is paid, but only for those refusals.
- **OpenAI-Compatible Fallback**: Automatically invokes an external API (OpenAI, OpenRouter, Groq, Together, or local vLLM) when all workers are offline or exhausted, or the picked worker refuses.
- **Reasoning Model Support**: Supports thinking/reasoning models (such as `o1`, `o3`, or custom reasoning models) with configurable `reasoning_effort` (`"low"`, `"medium"`, `"high"`), set in config only: a request's `effort` targets the agy model variant and is never carried over to the fallback model.
- **Universal Response Format**: Fallback responses are normalized to match the `agy` worker schema (`response`, `status`, `conversation_id`, `duration_seconds`, `usage.input_tokens`, `usage.output_tokens`, `usage.thinking_tokens`) while preserving standard OpenAI keys (`prompt_tokens`, `completion_tokens`) for complete dual compatibility.
- **Built-in CLI Validator**: Run `python3 check_config.py` to inspect syntax, credentials, and system environment with colored terminal output.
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

# Remote worker nodes (polled concurrently for quotas and load balancing)
workers:
  - host: llm1.example.com
    user: admin
    password: worker1-password

  - host: llm2.example.com
    user: admin
    password: worker2-password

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
| `workers` | `list` | Router | List of worker objects with `host`, `user`, and `password`. |
| `fallback` | `object` | No | Optional external API fallback configuration. |
| `fallback.enabled` | `bool` | Yes* | Enables or disables API fallback (*if `fallback` block present). |
| `fallback.api_key` | `string` | Yes* | API key for OpenAI or any compatible provider. |
| `fallback.base_url` | `string` | No | Base API URL (default: `https://api.openai.com/v1`). |
| `fallback.model` | `string` | No | Fallback model name (default: `gpt-4o-mini`). |
| `fallback.reasoning_effort` | `string` | No | Reasoning depth for thinking models: `"low"`, `"medium"`, `"high"`. Omit for standard models. |
| `fallback.timeout` | `int` | No | HTTP request timeout in seconds, 1–600 (default: `120`). The fallback's own budget: it is not reduced by the request's `timeout` nor by the time spent on workers. |
| `fallback.max_tokens` | `int` | No | Maximum completion tokens. If omitted, uses model default. |
| `workers[].backend` | `string` | No | `agy` (default) or `codex`: which backend of that node the entry routes to (see "Codex backend"). |
| `workers[].max_inflight` | `int` | No | Interleave mode only: calls in flight this worker gets at most. Omit = no cap. |
| `codex` | `object` | No | This node's Codex backend (worker side; see "Codex backend"). |
| `codex.enabled` | `bool` | Yes* | Enables the Codex backend (*if the `codex` block is present). |
| `codex.model` | `string` | Yes* | Codex model, e.g. `gpt-6-luna`. No default. |
| `codex.reasoning_effort` | `string` | Yes* | `low`, `medium`, `high` or `xhigh`. No default. |
| `codex.timeout` | `int` | Yes* | Seconds, 1–3600: upper bound of one `codex exec` run; the request's `timeout` may cut it shorter. |
| `codex.max_inflight` | `int` | No | Interleave mode: cap for `local-codex`. |
| `interleave` | `object` | No | Router side; off when absent (see "Interleave mode"). |
| `interleave.enabled` | `bool` | Yes* | Turns interleave mode on. |
| `interleave.codex_every` | `int` | No | Every N-th call is a Codex turn (default `2`: every second call). |
| `telegram_bot_token` | `string` | No | Router side: Bot API token (`<bot id>:<secret>`) for the alerts (see "Telegram alerts"). Both Telegram keys or neither. |
| `telegram_chat_id` | `int`/`string` | No | Router side: chat the alerts go to (an integer id or `@channel`). |
| `fallback.service_tier` | `string` | No | Sent verbatim as the request's `service_tier` (OpenAI: `"flex"` is half the price of the default tier, slower). Omit for providers without tiers. If the provider answers HTTP 429 to a tiered request (Flex has no spare capacity), the router retries once without `service_tier`, on the provider's default tier. The tier actually served is returned in the response's `service_tier`. |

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
  "is_router": false
}
```
A router instance is the single source of truth about its workers and adds:

| key | meaning |
|---|---|
| `workers_in_cooldown` | workers left out of selection after a refusal (see "Refusal cooldown" below): `host`, `since`, `until`, `reason` (HTTP code plus up to 200 characters of the worker's error text) |
| `workers_exhausted` | workers whose account quota is used up (the refusal says `Individual quota reached` or `RESOURCE_EXHAUSTED`), left out of selection until the reset the refusal names (see "Quota exhaustion" below): `host`, `since`, `until`, `reason` as in `workers_in_cooldown`. Not a reason for `degraded`: nothing can be done but wait |
| `workers_offline` | workers whose `/limits` poll failed 3 times in a row (see "Background worker poll" below): `host`, `since` (the first failed poll of the streak), `reason` (HTTP code or network error, up to 200 characters) |
| `workers_total` | number of configured workers, the node's own worker (`local`) in hybrid mode included |
| `last_poll` | end of the last completed background poll cycle, `null` before the first one |
| `fallback_only` | `true` when no worker can take a call: every configured worker is exhausted, in cooldown or offline, so every call goes to the fallback (HTTP 503 without one) |
| `poller_stale` | present (and `true`) only when no poll cycle has completed for more than 5 minutes |

`status` is `degraded` when `workers_in_cooldown` or `workers_offline` is not empty, `poller_stale` is set or `fallback_only` is `true`; `workers_exhausted` alone keeps it `ok`. The HTTP code stays 200. Times are UTC. Nothing from the config but worker host names is shown.
```json
{
  "status": "degraded",
  "is_worker": false,
  "is_router": true,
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
A worker-only instance returns just the three base keys.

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
   The request's `timeout` (default `300` s) bounds the worker attempt. The fallback then gets `fallback.timeout` in full. Worst case of one `/router/chat` call: `4 s (limits poll) + timeout + fallback.timeout`; with `timeout: 600` and `fallback.timeout: 600` that is 4 + 600 + 600 = 1204 s. A client's HTTP timeout must be at least that sum.

---

## Codex backend (ChatGPT subscription)

A worker node can offer a second backend next to agy: the Codex CLI (`codex exec`) logged in with a ChatGPT
subscription. It is enabled by the node's own `codex` section and mounted under `/codex`:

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

## Interleave mode

`interleave.enabled: true` (router side, off by default; when off, selection is exactly the ordinary one) spreads
calls between the agy group and the Codex group:

- Workers are grouped by backend, in config order (`local` first in hybrid mode).
- Call k of this router process (counted from 0) is a Codex turn when `k % codex_every == codex_every - 1`,
  otherwise an agy turn. With `codex_every: 2` and five agy workers: G1, C, G2, C, G3, C, G4, C, G5, C, G1, …
- A turn takes the first worker of its group, starting at the group's pointer, that can take the call: online,
  quota left, not in cooldown, not exhausted, and below its `max_inflight` (if set). The pointer moves just past
  it. A worker that cannot take the call is skipped; it keeps its place in the cycle, so when it is back the
  pointer reaches it on its next pass: no gap in the rotation, no burst of catch-up calls.
- A group with no such worker gives its turn to the other group: Codex exhausted → every call round-robin over
  the agy workers, alternation resumes by itself when Codex resets; every agy worker exhausted → every call to
  Codex within its `max_inflight`.
- **A busy worker is waited for, not replaced by the paid fallback.** When workers have quota but every one of
  them is at its `max_inflight`, the call waits for a slot (up to `SLOT_WAIT_SECONDS` = 1800 s over the whole
  call, both attempts) and takes its turn when one frees; a waiting call moves neither the turn counter nor a
  pointer. Only when no slot frees in that time, or no worker has quota at all, the call goes to the fallback
  (HTTP 503 without one). Before 22.12.2026 a busy group sent the call to the fallback at once: tester2 sends up
  to 8 calls at a time against Codex's `max_inflight: 3`, so with the agy workers out of quota 1204 of 3789
  calls on 21.12.2026 were paid for while Codex had quota and refused nothing.
- Turn counter, pointers and in-flight counts change under one lock: concurrent calls never take the same turn.
- **Refusal:** the refusing worker is treated as today (15-minute cooldown, or out until the quota reset; nothing
  for a read timeout or an unusable answer), and the call is retried ONCE on the next worker of the interleave
  order, the refused one excluded — normally a worker of the other group, since the retry takes the next turn.
  Only a second refusal goes to the fallback. This loses fewer calls to the paid fallback than going straight to
  it; the price is time: the worst case of one `/router/chat` call becomes
  `4 s + SLOT_WAIT_SECONDS + 2 × timeout + fallback.timeout` (the client's HTTP timeout must cover it).
  The retry takes a turn of its own, so after a refusal the Codex turns fall on the other parity of the call count.
  A refusal is seen by the next call at once: the cooldown is recorded before the next selection.
- The rotation lives in memory: a restart of the router starts again at the first worker of each group. Cooldowns
  and quota-exhaustion records are in memory too, as before.

**Shares per subscription** with five agy workers and one Codex: `codex_every: N` gives Codex `1/N` of the calls and
each agy worker `(1 - 1/N) / 5`.

| `codex_every` | Codex | each agy worker |
|---|---|---|
| 2 | 50 % | 10 % |
| 3 | 33 % | 13 % |
| 4 | 25 % | 15 % |
| 6 | 17 % | 17 % (even) |

---

## Testing

Run the comprehensive test suite (197 standard library unittest tests covering the Codex backend, interleave mode, Telegram alerts, YAML configuration parsing, quota tracking, worker ranking, refusal handling, fallback mocking, and Unicode safety):

```bash
venv/bin/python test_all.py -v
```

Validate your live configuration at any time:
```bash
venv/bin/python check_config.py
```

---

## Updating

To pull the latest updates and restart the service:

```bash
cd ~/GitHub/llm-router
git pull
venv/bin/pip install -r requirements.txt
sudo systemctl restart llm-router
```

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
