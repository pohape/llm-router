"""Comprehensive test suite for llm-router using standard library unittest."""

import base64
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from flask import Flask
import requests

from auth import setup_auth
from config import AppConfig, WorkerTarget, load_config, parse_bool, validate_config_data
from executor import AgyExecutionError, execute_prompt, extract_json_payload
from fallback import (
    FallbackConfig,
    FallbackError,
    call_openai_fallback,
    normalize_usage,
    schema_is_strict_compatible,
)
from limiter import LimitsTracker, parse_quota_data
from router import (
    WorkerStatus,
    create_router_blueprint,
    get_model_quota_group,
    select_best_workers,
)
from worker import create_worker_blueprint


class TestConfig(unittest.TestCase):
    def test_parse_bool(self):
        self.assertTrue(parse_bool(True))
        self.assertFalse(parse_bool(False))
        self.assertTrue(parse_bool(1))
        self.assertFalse(parse_bool(0))
        self.assertTrue(parse_bool("true"))
        self.assertFalse(parse_bool("False"))
        self.assertTrue(parse_bool("1"))
        self.assertFalse(parse_bool("0"))
        self.assertIsNone(parse_bool("invalid"))
        self.assertIsNone(parse_bool(None))

    def test_validate_config_both_false(self):
        data = {
            "is_worker": False,
            "is_router": False,
            "port": 8741,
            "user": "admin",
            "password": "changeme"
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("At least one mode must be enabled" in err for err in errors))

    def test_validate_config_router_without_workers(self):
        data = {
            "is_worker": False,
            "is_router": True,
            "default_model": "Gemini 4 Hydrogen (High)",
            "port": 8741,
            "user": "admin",
            "password": "changeme",
            "workers": []
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("workers" in err.lower() for err in errors))

    def test_validate_config_router_without_default_model(self):
        data = {
            "is_worker": False,
            "is_router": True,
            "port": 8741,
            "user": "admin",
            "password": "changeme",
            "workers": [{"host": "w1.example.com", "user": "u", "password": "p"}]
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("default_model" in err for err in errors))

    def test_clean_host(self):
        w1 = WorkerTarget("https://llm1.example.com/", "u", "p")
        self.assertEqual(w1.clean_host, "llm1.example.com")
        self.assertEqual(w1.base_url, "https://llm1.example.com")

        w2 = WorkerTarget("http://llm2.example.com:8443", "u", "p")
        self.assertEqual(w2.clean_host, "llm2.example.com:8443")
        self.assertEqual(w2.base_url, "https://llm2.example.com:8443")


class TestYAMLLoading(unittest.TestCase):
    def test_load_config_yaml_valid(self):
        yaml_content = """
is_worker: false
is_router: true
default_model: Gemini 4 Hydrogen (High)
port: 8741
user: testuser
password: testpass
workers:
  - host: w1.example.com
    user: u
    password: p
fallback:
  enabled: true
  api_key: sk-proj-1234567890
  model: gpt-6-luna
  reasoning_effort: high
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            cfg = load_config(temp_path)
            self.assertFalse(cfg.is_worker)
            self.assertTrue(cfg.is_router)
            self.assertEqual(cfg.user, "testuser")
            self.assertEqual(cfg.password, "testpass")
            self.assertEqual(cfg.default_model, "Gemini 4 Hydrogen (High)")
            self.assertEqual(len(cfg.workers), 1)
            self.assertEqual(cfg.workers[0].clean_host, "w1.example.com")
            self.assertIsNotNone(cfg.fallback)
            self.assertEqual(cfg.fallback.model, "gpt-6-luna")
            self.assertEqual(cfg.fallback.reasoning_effort, "high")
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_load_config_yaml_invalid_syntax(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("key: [unclosed list")
            temp_path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(temp_path)
            self.assertIn("not valid YAML", str(ctx.exception))
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_load_config_yaml_not_dict(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("- item1\n- item2\n")
            temp_path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(temp_path)
            self.assertIn("must define a YAML dictionary", str(ctx.exception))
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_load_config_file_not_found(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_config("/nonexistent/path/to/config.yaml")
        self.assertIn("config.example.yaml", str(ctx.exception))


class TestHybridLocalWorker(unittest.TestCase):
    """In hybrid mode the node's own worker is a routing target reached over loopback HTTP."""

    BASE = """
default_model: Gemini 4 Hydrogen (High)
port: 8799
user: selfuser
password: selfpass
"""

    def _load(self, yaml_tail):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(self.BASE + yaml_tail)
            temp_path = f.name
        try:
            with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
                return load_config(temp_path)
        finally:
            import os
            os.remove(temp_path)

    def test_hybrid_adds_local_target(self):
        cfg = self._load("""
is_worker: true
is_router: true
workers:
  - host: w1.example.com
    user: u
    password: p
""")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local", "w1.example.com"])
        local = cfg.workers[0]
        self.assertEqual(local.base_url, "http://127.0.0.1:8799")
        self.assertEqual((local.user, local.password), ("selfuser", "selfpass"))
        self.assertEqual(cfg.workers[1].base_url, "https://w1.example.com")

    def test_hybrid_without_workers_routes_to_local_only(self):
        cfg = self._load("is_worker: true\nis_router: true\n")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local"])

    def test_router_only_has_no_local_target(self):
        cfg = self._load("""
is_worker: false
is_router: true
workers:
  - host: w1.example.com
    user: u
    password: p
""")
        self.assertEqual([w.clean_host for w in cfg.workers], ["w1.example.com"])

    def test_router_only_still_requires_workers(self):
        data = {"is_worker": False, "is_router": True, "default_model": "m", "port": 8799,
                "user": "u", "password": "p"}
        errors = [msg for lvl, msg in validate_config_data(data) if lvl == "ERROR"]
        self.assertTrue(any("workers" in err.lower() for err in errors))

    def test_explicit_loopback_worker_is_not_doubled(self):
        cfg = self._load("""
is_worker: true
is_router: true
workers:
  - host: 127.0.0.1
    user: u
    password: p
  - host: http://localhost:8799/
    user: u
    password: p
  - host: 127.0.0.1:9000
    user: u
    password: p
""")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local", "127.0.0.1:9000"])
        data = {"is_worker": True, "is_router": True, "default_model": "m", "port": 8799,
                "user": "u", "password": "p",
                "workers": [{"host": "127.0.0.1", "user": "u", "password": "p"}]}
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            warns = [msg for lvl, msg in validate_config_data(data) if lvl == "WARN"]
        self.assertTrue(any("this node itself" in w for w in warns))

    def test_router_proxies_to_local_target_with_own_credentials(self):
        cfg = self._load("is_worker: true\nis_router: true\n")
        app = Flask(__name__)
        app.register_blueprint(create_router_blueprint(cfg.workers, default_model=cfg.default_model))
        local = cfg.workers[0]
        status = WorkerStatus(target=local, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)
        resp = MagicMock(status_code=200, content=b'{"status": "SUCCESS"}',
                         headers={"Content-Type": "application/json"})
        with patch("router.poll_worker_limits", return_value=status), \
                patch("requests.post", return_value=resp) as post:
            res = app.test_client().post("/router/chat", json={"prompt": "hi"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Routed-Worker"), "local")
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8799/chat")
        self.assertEqual(post.call_args.kwargs["auth"], ("selfuser", "selfpass"))

    def test_poll_local_limits_uses_loopback_url(self):
        from router import poll_worker_limits
        local = WorkerTarget("local", "selfuser", "selfpass", url="http://127.0.0.1:8799")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"groups": {"gemini": {"weekly_remaining": 0.5, "five_hour_remaining": 0.4}}}
        with patch("requests.get", return_value=resp) as get:
            st = poll_worker_limits(local)
        self.assertTrue(st.is_online)
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8799/limits")
        self.assertEqual(get.call_args.kwargs["auth"], ("selfuser", "selfpass"))


class TestQuotaParsing(unittest.TestCase):
    def test_parse_quota_data_normal(self):
        sample_json = {
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {"window": "weekly", "remaining_fraction": 0.95, "reset_time": "2026-11-11T00:00:00Z"},
                                {"window": "5h", "remaining_fraction": 1.0, "reset_time": "2026-11-05T00:00:00Z"}
                            ]
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {"window": "weekly", "remaining_fraction": 0.45, "reset_time": "2026-11-11T00:00:00Z"},
                                {"window": "5h", "remaining_fraction": 0.80, "reset_time": "2026-11-05T00:00:00Z"}
                            ]
                        }
                    ]
                }
            }
        }
        parsed = parse_quota_data(sample_json)
        self.assertEqual(parsed["gemini"]["weekly_remaining"], 0.95)
        self.assertEqual(parsed["gemini"]["five_hour_remaining"], 1.0)
        self.assertEqual(parsed["claude_gpt"]["weekly_remaining"], 0.45)
        self.assertEqual(parsed["claude_gpt"]["five_hour_remaining"], 0.80)

    def test_parse_quota_data_malformed(self):
        # Empty or null structures must not crash
        self.assertEqual(parse_quota_data({})["gemini"]["weekly_remaining"], 0.0)
        self.assertEqual(parse_quota_data({"command": None})["gemini"]["weekly_remaining"], 0.0)
        self.assertEqual(parse_quota_data({"command": {"data": None}})["claude_gpt"]["weekly_remaining"], 0.0)


class TestRouterLogic(unittest.TestCase):
    def test_get_model_quota_group(self):
        self.assertEqual(get_model_quota_group("Gemini 4 Hydrogen (High)"), "gemini")
        self.assertEqual(get_model_quota_group("Gemini-2.5-pro"), "gemini")
        self.assertEqual(get_model_quota_group("claude-sonnet-4"), "claude_gpt")
        self.assertEqual(get_model_quota_group("gpt-4o"), "claude_gpt")

    def test_select_best_workers_filtering(self):
        w1 = WorkerTarget("llm1.example.com", "u", "p")
        w2 = WorkerTarget("llm2.example.com", "u", "p")
        w3 = WorkerTarget("llm3.example.com", "u", "p")

        # Worker 1: 5h=1.0, but weekly=0.0 (exhausted!)
        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=1.0)
        # Worker 2: 5h=0.5, weekly=0.8
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=0.8, gemini_5h=0.5)
        # Worker 3: 5h=0.9, weekly=0.9
        s3 = WorkerStatus(target=w3, is_online=True, status_code=200, gemini_weekly=0.9, gemini_5h=0.9)

        ranked = select_best_workers([s1, s2, s3], quota_group="gemini")
        # s1 must be filtered out because weekly is 0.0
        self.assertEqual(len(ranked), 2)
        # s3 (0.9) must come before s2 (0.5)
        self.assertEqual(ranked[0][0].target.clean_host, "llm3.example.com")
        self.assertEqual(ranked[1][0].target.clean_host, "llm2.example.com")

    def test_select_best_workers_skips_exhausted_five_hour_quota(self):
        idle = WorkerStatus(target=WorkerTarget("llm1.example.com", "u", "p"), is_online=True, status_code=200,
                            gemini_weekly=0.7, gemini_5h=0.0)
        busy = WorkerStatus(target=WorkerTarget("llm2.example.com", "u", "p"), is_online=True, status_code=200,
                            gemini_weekly=0.8, gemini_5h=0.3)
        ranked = select_best_workers([idle, busy], quota_group="gemini")
        self.assertEqual(["llm2.example.com"], [w.target.clean_host for w, _ in ranked])


class TestHTTPAuthAndEndpoints(unittest.TestCase):
    def test_http_auth_and_health(self):
        app = Flask(__name__)
        setup_auth(app, "testuser", "testpass", public_paths={"/health"})

        @app.route("/health", strict_slashes=False)
        def health():
            return {"status": "ok"}

        @app.route("/protected")
        def protected():
            return {"secret": 42}

        client = app.test_client()

        # /health without auth -> 200
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "ok")

        # /health/ with trailing slash -> 200
        res = client.get("/health/")
        self.assertEqual(res.status_code, 200)

        # /protected without auth -> 401
        res = client.get("/protected")
        self.assertEqual(res.status_code, 401)

        # /protected with wrong password -> 401
        bad_auth = base64.b64encode(b"testuser:wrongpass").decode("ascii")
        res = client.get("/protected", headers={"Authorization": f"Basic {bad_auth}"})
        self.assertEqual(res.status_code, 401)

        # /protected with correct auth -> 200
        good_auth = base64.b64encode(b"testuser:testpass").decode("ascii")
        res = client.get("/protected", headers={"Authorization": f"Basic {good_auth}"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["secret"], 42)

    def test_worker_endpoints(self):
        app = Flask(__name__)
        mock_tracker = MagicMock(spec=LimitsTracker)
        mock_tracker.get_limits.return_value = {
            "updated_at": 123456,
            "groups": {"gemini": {"weekly_remaining": 1.0, "five_hour_remaining": 1.0}}
        }

        bp = create_worker_blueprint(tracker=mock_tracker, agy_binary="/bin/echo")
        app.register_blueprint(bp)
        client = app.test_client()

        # GET /limits -> returns mocked limits
        res = client.get("/limits")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["updated_at"], 123456)

        # POST /chat without JSON body -> 400
        res = client.post("/chat", data="not json", content_type="text/plain")
        self.assertEqual(res.status_code, 400)

        # POST /chat with empty prompt -> 400
        res = client.post("/chat", json={"prompt": ""})
        self.assertEqual(res.status_code, 400)

        # POST /chat with missing model -> 400
        res = client.post("/chat", json={"prompt": "hello"})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Missing or empty 'model'", res.get_json()["error"])

        # POST /chat with empty/whitespace model -> 400
        res = client.post("/chat", json={"prompt": "hello", "model": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Missing or empty 'model'", res.get_json()["error"])

    def test_extract_json_payload(self):
        # Plain json
        self.assertEqual(extract_json_payload('{"a": 1}'), {"a": 1})

        # CLI output with error lines before JSON
        dirty = """error: Individual quota reached.
AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED"}
{"conversation_id":"xyz","status":"ERROR","error":"quota reached"}"""
        parsed = extract_json_payload(dirty)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["conversation_id"], "xyz")
        self.assertEqual(parsed["status"], "ERROR")

    def test_router_worker_502_without_fallback_is_502(self):
        app = Flask(__name__)
        w1 = WorkerTarget("worker1.example.com", "u", "p")
        w2 = WorkerTarget("worker2.example.com", "u", "p")

        bp = create_router_blueprint([w1, w2], default_model="Gemini 4 Hydrogen (High)")
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.8)

        posted = []
        with patch("router.poll_worker_limits", side_effect=[s1, s2]):
            # worker1 (the pick) returns 502; worker2 would answer but must not be asked
            def mock_post(url, **kwargs):
                posted.append(url)
                mock_resp = MagicMock()
                if "worker1.example.com" in url:
                    mock_resp.status_code = 502
                    mock_resp.text = "Gateway Error"
                    mock_resp.content = b'{"error": "gateway down"}'
                    mock_resp.headers = {"Content-Type": "application/json"}
                    return mock_resp
                else:
                    mock_resp.status_code = 200
                    mock_resp.content = b'{"status": "SUCCESS", "response": "Routed to worker 2"}'
                    mock_resp.headers = {"Content-Type": "application/json"}
                    return mock_resp

            with patch("requests.post", side_effect=mock_post):
                res = client.post("/router/chat", json={"prompt": "test prompt", "model": "Gemini 4 Hydrogen (High)"})
                self.assertEqual(res.status_code, 502)
                self.assertIn("worker1.example.com returned HTTP 502", res.get_json()["worker_error"])
                self.assertEqual(posted, ["https://worker1.example.com/chat"])


    def test_router_worker_429_without_fallback_is_502(self):
        app = Flask(__name__)
        w1 = WorkerTarget("worker1.example.com", "u", "p")
        w2 = WorkerTarget("worker2.example.com", "u", "p")

        bp = create_router_blueprint([w1, w2], default_model="Gemini 4 Hydrogen (High)")
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.95)
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.90)

        posted = []
        with patch("router.poll_worker_limits", side_effect=[s1, s2]):
            def mock_post(url, **kwargs):
                posted.append(url)
                mock_resp = MagicMock()
                if "worker1.example.com" in url:
                    mock_resp.status_code = 429
                    mock_resp.text = "Quota reached"
                    mock_resp.content = b'{"error": "quota reached"}'
                    mock_resp.headers = {"Content-Type": "application/json"}
                    return mock_resp
                else:
                    mock_resp.status_code = 200
                    mock_resp.content = b'{"status": "SUCCESS", "response": "From worker 2"}'
                    mock_resp.headers = {"Content-Type": "application/json"}
                    return mock_resp

            with patch("requests.post", side_effect=mock_post):
                res = client.post("/router/chat", json={"prompt": "hello", "model": "Gemini 4 Hydrogen (High)"})
                self.assertEqual(res.status_code, 502)
                self.assertIn("HTTP 429", res.get_json()["worker_error"])
                self.assertEqual(posted, ["https://worker1.example.com/chat"])


class TestFallbackConfig(unittest.TestCase):
    """Group A: Fallback configuration validation."""

    def test_fallback_config_valid(self):
        data = {
            "is_worker": False, "is_router": True, "port": 8741,
            "user": "u", "password": "p",
            "default_model": "Gemini 4 Hydrogen (High)",
            "workers": [{"host": "w.example.com", "user": "u", "password": "p"}],
            "fallback": {
                "enabled": True,
                "api_key": "sk-proj-realkey123456789",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4o-mini",
                "timeout": 120,
                "max_tokens": 16384
            }
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertEqual(errors, [])
        ok_msgs = " ".join(msg for lvl, msg in results if lvl == "OK")
        self.assertIn("Fallback API key", ok_msgs)
        self.assertIn("Fallback model", ok_msgs)

    def test_fallback_config_disabled(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741,
            "user": "u", "password": "p",
            "fallback": {"enabled": False, "api_key": "sk-unused"}
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertEqual(errors, [])
        ok_msgs = " ".join(msg for lvl, msg in results if lvl == "OK")
        self.assertIn("disabled", ok_msgs.lower())

    def test_fallback_config_missing_section(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741,
            "user": "u", "password": "p"
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertEqual(errors, [])
        ok_msgs = " ".join(msg for lvl, msg in results if lvl == "OK")
        self.assertIn("No fallback section", ok_msgs)

    def test_fallback_config_enabled_no_key(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741,
            "user": "u", "password": "p",
            "fallback": {"enabled": True, "api_key": ""}
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("api_key" in err for err in errors))

    def test_fallback_config_placeholder_key(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741,
            "user": "u", "password": "p",
            "fallback": {"enabled": True, "api_key": "sk-your-api-key-here"}
        }
        results = validate_config_data(data)
        warns = [msg for lvl, msg in results if lvl == "WARN"]
        self.assertTrue(any("placeholder" in w for w in warns))

    def test_fallback_config_defaults(self):
        from config import _parse_fallback_config
        data = {
            "fallback": {
                "enabled": True,
                "api_key": "sk-test-key-1234"
            }
        }
        cfg = _parse_fallback_config(data)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.base_url, "https://api.openai.com/v1")
        self.assertEqual(cfg.model, "gpt-4o-mini")
        self.assertEqual(cfg.timeout, 120)
        self.assertIsNone(cfg.max_tokens)
        self.assertIsNone(cfg.reasoning_effort)

    def test_fallback_config_reasoning_effort_valid(self):
        for eff in ("low", "medium", "high"):
            data = {
                "is_worker": False, "is_router": True, "port": 8741,
                "user": "u", "password": "p",
                "default_model": "Gemini 4 Hydrogen (High)",
                "workers": [{"host": "w.example.com", "user": "u", "password": "p"}],
                "fallback": {"enabled": True, "api_key": "sk-real-1234", "reasoning_effort": eff}
            }
            results = validate_config_data(data)
            errors = [msg for lvl, msg in results if lvl == "ERROR"]
            self.assertEqual(errors, [])

    def test_fallback_config_reasoning_effort_invalid(self):
        data = {
            "is_worker": False, "is_router": True, "port": 8741,
            "user": "u", "password": "p",
            "default_model": "Gemini 4 Hydrogen (High)",
            "workers": [{"host": "w.example.com", "user": "u", "password": "p"}],
            "fallback": {"enabled": True, "api_key": "sk-real-1234", "reasoning_effort": "extreme"}
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("reasoning_effort" in e for e in errors))

    def test_normalize_usage_with_reasoning(self):
        raw = {
            "prompt_tokens": 15,
            "completion_tokens": 40,
            "total_tokens": 55,
            "completion_tokens_details": {"reasoning_tokens": 12}
        }
        u = normalize_usage(raw)
        self.assertEqual(u["input_tokens"], 15)
        self.assertEqual(u["output_tokens"], 40)
        self.assertEqual(u["total_tokens"], 55)
        self.assertEqual(u["thinking_tokens"], 12)
        self.assertEqual(u["prompt_tokens"], 15)
        self.assertEqual(u["completion_tokens"], 40)

    def test_normalize_usage_empty(self):
        u = normalize_usage(None)
        self.assertEqual(u["input_tokens"], 0)
        self.assertEqual(u["output_tokens"], 0)
        self.assertEqual(u["thinking_tokens"], 0)

    def test_fallback_config_null_fields(self):
        """Ensure JSON with explicit null values parses with defaults without crashing."""
        from config import _parse_fallback_config
        data = {
            "fallback": {
                "enabled": True,
                "api_key": "sk-test-key-1234",
                "base_url": None,
                "model": None,
                "timeout": None,
                "max_tokens": None,
            }
        }
        cfg = _parse_fallback_config(data)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.base_url, "https://api.openai.com/v1")
        self.assertEqual(cfg.model, "gpt-4o-mini")
        self.assertEqual(cfg.timeout, 120)
        self.assertIsNone(cfg.max_tokens)
        self.assertIsNone(cfg.reasoning_effort)


class TestFallbackAPI(unittest.TestCase):
    """Group B: OpenAI-compatible API call mocking."""

    def _make_config(self):
        return FallbackConfig(
            api_key="sk-test-key-1234",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            timeout=30,
            max_tokens=1024
        )

    def test_openai_fallback_success(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "chatcmpl-test12345",
            "choices": [{"message": {"content": "Hello from OpenAI"}}],
            "model": "gpt-4o-mini-2024-07-18",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "completion_tokens_details": {"reasoning_tokens": 3}
            }
        }
        with patch("fallback.requests.post", return_value=mock_resp):
            result = call_openai_fallback("Say hello", self._make_config())
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["response"], "Hello from OpenAI")
        self.assertEqual(result["source"], "openai-fallback")
        self.assertEqual(result["model"], "gpt-4o-mini-2024-07-18")
        self.assertEqual(result["conversation_id"], "chatcmpl-test12345")
        self.assertGreaterEqual(result["duration_seconds"], 0.0)
        self.assertEqual(result["usage"]["input_tokens"], 10)
        self.assertEqual(result["usage"]["output_tokens"], 5)
        self.assertEqual(result["usage"]["total_tokens"], 15)
        self.assertEqual(result["usage"]["thinking_tokens"], 3)
        self.assertEqual(result["usage"]["prompt_tokens"], 10)
        self.assertEqual(result["usage"]["completion_tokens"], 5)

    def test_openai_fallback_401(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.json.return_value = {"error": {"message": "Invalid API key"}}
        mock_resp.text = "Invalid API key"
        with patch("fallback.requests.post", return_value=mock_resp):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("401", ctx.exception.message)

    def test_openai_fallback_429(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.json.return_value = {"error": {"message": "Rate limit exceeded"}}
        mock_resp.text = "Rate limit exceeded"
        with patch("fallback.requests.post", return_value=mock_resp):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("429", ctx.exception.message)

    def test_openai_fallback_500(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.json.return_value = {"error": {"message": "Internal server error"}}
        mock_resp.text = "Internal server error"
        with patch("fallback.requests.post", return_value=mock_resp):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("500", ctx.exception.message)

    def test_openai_fallback_timeout(self):
        import requests as req_lib
        with patch("fallback.requests.post", side_effect=req_lib.exceptions.Timeout("timed out")):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("timed out", ctx.exception.message.lower())
            self.assertEqual(ctx.exception.status_code, 504)

    def test_openai_fallback_connection_error(self):
        import requests as req_lib
        with patch("fallback.requests.post", side_effect=req_lib.exceptions.ConnectionError("refused")):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("connection", ctx.exception.message.lower())

    def test_openai_fallback_malformed_json(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.side_effect = ValueError("bad json")
        with patch("fallback.requests.post", return_value=mock_resp):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("invalid JSON", ctx.exception.message)

    def test_openai_fallback_error_string(self):
        """API returned a string error instead of an object."""
        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.json.return_value = {"error": "Custom gateway error string"}
        mock_resp.text = '{"error": "Custom gateway error string"}'
        with patch("fallback.requests.post", return_value=mock_resp):
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", self._make_config())
            self.assertIn("Custom gateway error string", ctx.exception.message)

    def test_openai_fallback_null_content(self):
        """API returned message with content: null (e.g. content_filter)."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": None}}],
            "model": "gpt-4o-mini",
            "usage": {"total_tokens": 10}
        }
        with patch("fallback.requests.post", return_value=mock_resp):
            result = call_openai_fallback("test", self._make_config())
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["response"], "")

    def test_fallback_utf8_cyrillic(self):
        """Russian prompt and Russian response preserve Unicode properly."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Привет, это ответ на русском!"}}],
            "model": "gpt-4o-mini"
        }
        with patch("fallback.requests.post", return_value=mock_resp):
            res = call_openai_fallback("Привет мир", self._make_config())
        self.assertEqual(res["response"], "Привет, это ответ на русском!")

    def test_openai_fallback_reasoning_effort_from_config(self):
        cfg = FallbackConfig(api_key="sk-test", reasoning_effort="high")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with patch("fallback.requests.post", return_value=mock_resp) as mock_post:
            call_openai_fallback("test", cfg)
            payload = mock_post.call_args.kwargs["json"]
            self.assertEqual(payload.get("reasoning_effort"), "high")


class TestFallbackServiceTier(unittest.TestCase):
    """fallback.service_tier: sent verbatim, one retry without it on HTTP 429, served tier reported."""

    @staticmethod
    def _resp(status, body):
        r = MagicMock()
        r.status_code = status
        r.json.return_value = body
        r.text = json.dumps(body)
        return r

    def test_tier_is_not_sent_when_not_configured(self):
        ok = self._resp(200, {"choices": [{"message": {"content": "ok"}}]})
        with patch("fallback.requests.post", return_value=ok) as mock_post:
            call_openai_fallback("test", FallbackConfig(api_key="sk-test"))
        self.assertNotIn("service_tier", mock_post.call_args.kwargs["json"])

    def test_tier_is_sent_and_served_tier_reported(self):
        ok = self._resp(200, {"choices": [{"message": {"content": "ok"}}], "service_tier": "flex"})
        with patch("fallback.requests.post", return_value=ok) as mock_post:
            result = call_openai_fallback("test", FallbackConfig(api_key="sk-test", service_tier="flex"))
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.kwargs["json"]["service_tier"], "flex")
        self.assertEqual(result["service_tier"], "flex")

    def test_429_on_tier_retries_once_on_default_tier(self):
        busy = self._resp(429, {"error": {"message": "Resource unavailable"}})
        ok = self._resp(200, {"choices": [{"message": {"content": "ok"}}], "service_tier": "default"})
        sent = []
        def post(url, headers, json, timeout):
            sent.append(dict(json))
            return busy if len(sent) == 1 else ok
        with patch("fallback.requests.post", side_effect=post):
            result = call_openai_fallback("test", FallbackConfig(api_key="sk-test", service_tier="flex"))
        self.assertEqual([p.get("service_tier") for p in sent], ["flex", None])
        self.assertEqual(result["service_tier"], "default")

    def test_429_on_retry_is_an_error(self):
        busy = self._resp(429, {"error": {"message": "Rate limit exceeded"}})
        with patch("fallback.requests.post", return_value=busy) as mock_post:
            with self.assertRaises(FallbackError) as ctx:
                call_openai_fallback("test", FallbackConfig(api_key="sk-test", service_tier="flex"))
        self.assertEqual(mock_post.call_count, 2)
        self.assertIn("429", ctx.exception.message)

    def test_429_without_tier_is_not_retried(self):
        busy = self._resp(429, {"error": {"message": "Rate limit exceeded"}})
        with patch("fallback.requests.post", return_value=busy) as mock_post:
            with self.assertRaises(FallbackError):
                call_openai_fallback("test", FallbackConfig(api_key="sk-test"))
        self.assertEqual(mock_post.call_count, 1)


class TestRouterFallbackIntegration(unittest.TestCase):
    """Group C: Router + fallback integration tests."""

    def _make_fb_config(self):
        return FallbackConfig(
            api_key="sk-test", base_url="https://api.openai.com/v1",
            model="gpt-4o-mini", timeout=30, max_tokens=1024
        )

    def _make_app_with_fallback(self, workers, fallback_config=None, default_model="Gemini 4 Hydrogen (High)"):
        app = Flask(__name__)
        bp = create_router_blueprint(workers, default_model=default_model, fallback_config=fallback_config)
        app.register_blueprint(bp)
        return app

    def test_all_quotas_exhausted_fallback(self):
        """C1: All workers online but weekly=0 → fallback fires."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        w2 = WorkerTarget("w2.example.com", "u", "p")
        app = self._make_app_with_fallback([w1, w2], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.5)
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.8)

        fb_result = {"status": "SUCCESS", "response": "From fallback", "source": "openai-fallback", "model": "gpt-4o-mini"}
        with patch("router.poll_worker_limits", side_effect=[s1, s2]):
            with patch("router.call_openai_fallback", return_value=fb_result):
                res = client.post("/router/chat", json={"prompt": "test", "model": "Gemini 4 Hydrogen (High)"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.get_json()["source"], "openai-fallback")
                self.assertEqual(res.headers.get("X-Routed-Worker"), "openai-fallback")
                self.assertEqual(res.headers.get("X-Routed-Model-Group"), "fallback")

    def test_half_offline_half_exhausted_fallback(self):
        """C2: 1 offline + 1 online with weekly=0 → fallback fires."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        w2 = WorkerTarget("w2.example.com", "u", "p")
        app = self._make_app_with_fallback([w1, w2], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=False, error="connection refused")
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.3)

        fb_result = {"status": "SUCCESS", "response": "Fallback OK", "source": "openai-fallback"}
        with patch("router.poll_worker_limits", side_effect=[s1, s2]):
            with patch("router.call_openai_fallback", return_value=fb_result):
                res = client.post("/router/chat", json={"prompt": "test", "model": "Gemini 4 Hydrogen (High)"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.get_json()["source"], "openai-fallback")

    def test_all_offline_fallback(self):
        """C3: All workers offline → fallback fires."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=False, error="timeout")
        fb_result = {"status": "SUCCESS", "response": "Fallback saved us", "source": "openai-fallback"}
        with patch("router.poll_worker_limits", return_value=s1):
            with patch("router.call_openai_fallback", return_value=fb_result):
                res = client.post("/router/chat", json={"prompt": "test"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.get_json()["source"], "openai-fallback")

    def test_all_workers_502_fallback(self):
        """C4: Workers online with quota, but all return 502 → fallback fires."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)
        fb_result = {"status": "SUCCESS", "response": "Fallback after 502", "source": "openai-fallback"}

        with patch("router.poll_worker_limits", return_value=s1):
            mock_worker_resp = MagicMock()
            mock_worker_resp.status_code = 502
            mock_worker_resp.text = "Bad Gateway"
            with patch("requests.post", return_value=mock_worker_resp):
                with patch("router.call_openai_fallback", return_value=fb_result):
                    res = client.post("/router/chat", json={"prompt": "test"})
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.get_json()["source"], "openai-fallback")

    def test_all_workers_429_fallback(self):
        """C5: Workers online with quota, but all return 429 → fallback fires."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)
        fb_result = {"status": "SUCCESS", "response": "Fallback after 429", "source": "openai-fallback"}

        with patch("router.poll_worker_limits", return_value=s1):
            mock_worker_resp = MagicMock()
            mock_worker_resp.status_code = 429
            mock_worker_resp.text = "Quota reached"
            with patch("requests.post", return_value=mock_worker_resp):
                with patch("router.call_openai_fallback", return_value=fb_result):
                    res = client.post("/router/chat", json={"prompt": "test"})
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.get_json()["source"], "openai-fallback")

    def test_no_fallback_configured_503(self):
        """C7: No fallback + all workers dead → 503."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], fallback_config=None)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.0)
        with patch("router.poll_worker_limits", return_value=s1):
            res = client.post("/router/chat", json={"prompt": "test"})
            self.assertEqual(res.status_code, 503)
            self.assertIn("No available workers", res.get_json()["error"])

    def test_fallback_also_fails_502(self):
        """C8: No eligible worker + fallback fails → 502 with the fallback error."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.0)

        with patch("router.poll_worker_limits", return_value=s1):
            with patch("router.call_openai_fallback", side_effect=FallbackError("OpenAI API returned 429")):
                res = client.post("/router/chat", json={"prompt": "test"})
                self.assertEqual(res.status_code, 502)
                data = res.get_json()
                self.assertIn("fallback", data["error"].lower())
                self.assertIn("429", data["fallback_error"])

    def test_worker_works_no_fallback_called(self):
        """C9: Worker succeeds → fallback NOT called."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)

        with patch("router.poll_worker_limits", return_value=s1):
            mock_worker_resp = MagicMock()
            mock_worker_resp.status_code = 200
            mock_worker_resp.content = b'{"status": "SUCCESS", "response": "From worker"}'
            mock_worker_resp.headers = {"Content-Type": "application/json"}
            with patch("requests.post", return_value=mock_worker_resp):
                with patch("router.call_openai_fallback") as fb_mock:
                    res = client.post("/router/chat", json={"prompt": "test"})
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.get_json()["response"], "From worker")
                    self.assertEqual(res.headers.get("X-Routed-Worker"), "w1.example.com")
                    fb_mock.assert_not_called()

    def test_worker_refusal_goes_straight_to_fallback(self):
        """C10: The picked worker refuses → fallback at once; worker2 is never called."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        w2 = WorkerTarget("w2.example.com", "u", "p")
        app = self._make_app_with_fallback([w1, w2], self._make_fb_config())
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.95)
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.90)

        posted = []
        with patch("router.poll_worker_limits", side_effect=[s1, s2]):
            def mock_post(url, **kwargs):
                posted.append(url)
                m = MagicMock()
                if "w1.example.com" in url:
                    m.status_code = 502
                    m.text = "Bad Gateway"
                    return m
                else:
                    m.status_code = 200
                    m.content = b'{"status": "SUCCESS", "response": "From w2"}'
                    m.headers = {"Content-Type": "application/json"}
                    return m

            fb_result = {"status": "SUCCESS", "response": "From fallback", "source": "openai-fallback"}
            with patch("requests.post", side_effect=mock_post):
                with patch("router.call_openai_fallback", return_value=fb_result) as fb_mock:
                    res = client.post("/router/chat", json={"prompt": "test"})
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.headers.get("X-Routed-Worker"), "openai-fallback")
                    self.assertEqual(res.get_json()["response"], "From fallback")
                    fb_mock.assert_called_once()
                    self.assertEqual(posted, ["https://w1.example.com/chat"])

    def test_worker_refusal_and_fallback_failure_is_502_with_both_errors(self):
        """C11: The picked worker refuses and the fallback fails → 502 naming both; no second worker."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        w2 = WorkerTarget("w2.example.com", "u", "p")
        app = self._make_app_with_fallback([w1, w2], self._make_fb_config())
        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.95)
        s2 = WorkerStatus(target=w2, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.90)
        with patch("router.poll_worker_limits", side_effect=[s1, s2]), \
                patch("requests.post", side_effect=requests.exceptions.ConnectionError("refused")) as post, \
                patch("router.call_openai_fallback", side_effect=FallbackError("OpenAI API returned 500")):
            res = app.test_client().post("/router/chat", json={"prompt": "test"})
        self.assertEqual(res.status_code, 502)
        data = res.get_json()
        self.assertEqual(data["error"], "Worker and fallback failed")
        self.assertIn("w1.example.com network error", data["worker_error"])
        self.assertIn("500", data["fallback_error"])
        self.assertEqual(post.call_count, 1)


class TestRouterFallbackEdgeCases(unittest.TestCase):
    """Group D: Edge cases for fallback."""

    def test_router_status_with_fallback(self):
        """D3: /router/status shows fallback_configured: true and default_model."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        fb = FallbackConfig(api_key="sk-test")
        app = Flask(__name__)
        bp = create_router_blueprint([w1], default_model="Gemini 4 Hydrogen (High)", fallback_config=fb)
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=1.0)
        with patch("router.poll_worker_limits", return_value=s1):
            res = client.get("/router/status")
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["fallback_configured"])
            self.assertEqual(data["default_model"], "Gemini 4 Hydrogen (High)")

    def test_router_status_without_fallback(self):
        """D4: /router/status shows fallback_configured: false."""
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = Flask(__name__)
        bp = create_router_blueprint([w1], default_model="Gemini 4 Hydrogen (High)", fallback_config=None)
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=1.0)
        with patch("router.poll_worker_limits", return_value=s1):
            res = client.get("/router/status")
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertFalse(data["fallback_configured"])
            self.assertEqual(data["default_model"], "Gemini 4 Hydrogen (High)")


class TestRouterModelForwardingAndValidation(unittest.TestCase):
    """Tests for router default_model resolution, forwarding, and validation."""

    def test_create_router_blueprint_invalid_default_model(self):
        w1 = WorkerTarget("w1.example.com", "u", "p")
        for bad_val in (None, "", "   "):
            with self.assertRaises(ValueError):
                create_router_blueprint([w1], default_model=bad_val)

    def test_router_injects_default_model_when_omitted(self):
        app = Flask(__name__)
        w1 = WorkerTarget("w1.example.com", "u", "p")
        bp = create_router_blueprint([w1], default_model="Gemini 4 Hydrogen (High)")
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=1.0)
        forwarded_bodies = []

        def mock_post(url, **kwargs):
            forwarded_bodies.append(kwargs.get("json", {}))
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.content = b'{"status": "SUCCESS", "response": "ok"}'
            mock_resp.headers = {"Content-Type": "application/json"}
            return mock_resp

        with patch("router.poll_worker_limits", return_value=s1):
            with patch("requests.post", side_effect=mock_post):
                res = client.post("/router/chat", json={"prompt": "test prompt without model"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(len(forwarded_bodies), 1)
                self.assertEqual(forwarded_bodies[0]["model"], "Gemini 4 Hydrogen (High)")

    def test_router_preserves_custom_model(self):
        app = Flask(__name__)
        w1 = WorkerTarget("w1.example.com", "u", "p")
        bp = create_router_blueprint([w1], default_model="Gemini 4 Hydrogen (High)")
        app.register_blueprint(bp)
        client = app.test_client()

        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=1.0)
        forwarded_bodies = []

        def mock_post(url, **kwargs):
            forwarded_bodies.append(kwargs.get("json", {}))
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.content = b'{"status": "SUCCESS", "response": "ok"}'
            mock_resp.headers = {"Content-Type": "application/json"}
            return mock_resp

        with patch("router.poll_worker_limits", return_value=s1):
            with patch("requests.post", side_effect=mock_post):
                res = client.post("/router/chat", json={"prompt": "custom", "model": "gemini-ultra-test"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(len(forwarded_bodies), 1)
                self.assertEqual(forwarded_bodies[0]["model"], "gemini-ultra-test")


class TestExecutorModelValidation(unittest.TestCase):
    """Tests for executor.py validation without fallback defaults."""

    def test_execute_prompt_empty_model(self):
        for bad_model in ("", "   ", None):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_prompt(agy_binary="/bin/echo", prompt="test", model=bad_model)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("Model cannot be empty", ctx.exception.message)

    def test_execute_prompt_empty_prompt(self):
        for bad_prompt in ("", "   ", None):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_prompt(agy_binary="/bin/echo", prompt=bad_prompt, model="gemini-model")
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("Prompt cannot be empty", ctx.exception.message)


class TestExecutorToolsDisabled(unittest.TestCase):
    """agy always runs a tool-less custom agent from agy_workspace/."""

    def _run(self, **kwargs):
        proc = MagicMock(returncode=0, stdout='{"status":"SUCCESS","response":"ok"}', stderr="")
        with patch("executor.subprocess.run", return_value=proc) as run:
            result = execute_prompt(agy_binary="agy", prompt="hi", model="gemini-model", **kwargs)
        return result, run.call_args

    def test_plain_prompt_uses_text_agent_in_workspace(self):
        import executor
        result, call = self._run()
        cmd = call.args[0]
        self.assertEqual(result["response"], "ok")
        self.assertEqual(cmd[cmd.index("--agent") + 1], executor.AGY_TEXT_AGENT)
        self.assertNotIn("--json-schema", cmd)
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertEqual(call.kwargs["cwd"], executor.AGY_WORKSPACE_DIR)

    def test_json_schema_uses_json_agent_and_flag(self):
        import executor
        schema = {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"]}
        _, call = self._run(json_schema=schema)
        cmd = call.args[0]
        self.assertEqual(cmd[cmd.index("--agent") + 1], executor.AGY_JSON_AGENT)
        self.assertEqual(json.loads(cmd[cmd.index("--json-schema") + 1]), schema)
        self.assertEqual(call.kwargs["cwd"], executor.AGY_WORKSPACE_DIR)

    def test_agy_runs_ipv4_only(self):
        _, call = self._run()
        env = call.kwargs["env"]
        self.assertEqual(env["GODEBUG"], "netdns=cgo")
        self.assertEqual(env["RES_OPTIONS"], "no-aaaa")
        self.assertIn("PATH", env)

    def test_invalid_json_schema_raises_400(self):
        for bad in ("{}", ["x"], {"type": "string"}, {}):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_prompt(agy_binary="agy", prompt="hi", model="gemini-model", json_schema=bad)
            self.assertEqual(ctx.exception.status_code, 400)

    def test_agent_files_declare_no_tools(self):
        import os
        import executor
        expected = {executor.AGY_TEXT_AGENT: "tools: []", executor.AGY_JSON_AGENT: "tools: [finish]"}
        for name, tools_line in expected.items():
            path = os.path.join(executor.AGY_WORKSPACE_DIR, ".agents", "agents", f"{name}.md")
            with open(path, encoding="utf-8") as f:
                frontmatter = f.read().split("---")[1]
            lines = [line.strip() for line in frontmatter.splitlines()]
            self.assertIn(f"name: {name}", lines)
            self.assertIn(tools_line, lines)
            self.assertIn("excludeDefaultComponents: true", lines)
            self.assertIn("inheritMcp: false", lines)

    def test_worker_forwards_json_schema(self):
        app = Flask(__name__)
        app.register_blueprint(create_worker_blueprint(tracker=MagicMock(), agy_binary="agy"))
        schema = {"type": "object", "properties": {}}
        with patch("worker.execute_prompt", return_value={"status": "SUCCESS"}) as ex:
            res = app.test_client().post("/chat", json={"prompt": "p", "model": "m", "json_schema": schema})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(ex.call_args.kwargs["json_schema"], schema)

class TestExecutorMissingStructuredOutputLog(unittest.TestCase):
    """A json_schema answer without structured_output is returned unchanged and logged once at WARNING."""

    SCHEMA = {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"]}

    def _run(self, stdout, stderr="", json_schema=SCHEMA):
        proc = MagicMock(returncode=0, stdout=stdout, stderr=stderr)
        with patch("executor.subprocess.run", return_value=proc), \
                self.assertLogs("llm-router.executor", level="INFO") as logs:
            result = execute_prompt(agy_binary="agy", prompt="secret prompt", model="gemini-model",
                                    json_schema=json_schema)
        return result, [r for r in logs.records if r.levelname == "WARNING"]

    def test_success_without_structured_output_is_logged(self):
        stdout = '{"status":"SUCCESS","response":"' + "x" * 2000 + '"}'
        result, warnings = self._run(stdout, stderr="line1\nline2")
        self.assertEqual(result["status"], "SUCCESS")
        self.assertNotIn("structured_output", result)
        self.assertEqual(len(warnings), 1)
        msg = warnings[0].getMessage()
        self.assertIn("keys=['response', 'status']", msg)
        self.assertIn(f"stdout_bytes={len(stdout)} stderr_bytes=11", msg)
        self.assertIn('stderr_head="line1\\nline2"', msg)
        self.assertNotIn("\n", msg)
        self.assertNotIn("secret prompt", msg)
        self.assertNotIn("x" * 600, msg)

    def test_unparseable_stdout_is_logged(self):
        _, warnings = self._run("not json")
        self.assertIn("keys=None", warnings[-1].getMessage())

    def test_answer_with_structured_output_is_not_logged(self):
        _, warnings = self._run('{"status":"SUCCESS","structured_output":{"notes":"n"}}')
        self.assertEqual(warnings, [])

    def test_text_request_is_not_logged(self):
        _, warnings = self._run('{"status":"SUCCESS","response":"ok"}', json_schema=None)
        self.assertEqual(warnings, [])


class TestExecutorEmptyRunRetry(unittest.TestCase):
    """agy ending a json_schema run without invoking the model is retried once on the same worker."""

    SCHEMA = {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"]}
    # The shape captured on helsinki1 on 2026-11-18: SUCCESS, empty response, zero input tokens.
    EMPTY = ('{"status":"SUCCESS","response":"","duration_seconds":0,"num_turns":1,'
             '"usage":{"input_tokens":0,"output_tokens":0}}')
    EMPTY_STDERR = "warning: run ended with no output and no recorded error\n"
    GOOD = '{"status":"SUCCESS","structured_output":{"notes":"n"},"usage":{"input_tokens":120}}'

    def _run(self, *procs, timeout_seconds=300):
        with patch("executor.subprocess.run", side_effect=list(procs)) as run, \
                self.assertLogs("llm-router.executor", level="INFO") as logs:
            result = execute_prompt(agy_binary="agy", prompt="secret prompt", model="gemini-model",
                                    json_schema=self.SCHEMA, timeout_seconds=timeout_seconds)
        return result, run, [r.getMessage() for r in logs.records if r.levelname == "WARNING"]

    def _proc(self, stdout, stderr=""):
        return MagicMock(returncode=0, stdout=stdout, stderr=stderr)

    def test_empty_run_is_retried_and_the_retry_answer_returned(self):
        result, run, warnings = self._run(self._proc(self.EMPTY, self.EMPTY_STDERR), self._proc(self.GOOD))
        self.assertEqual(result["structured_output"], {"notes": "n"})
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args, run.call_args_list[1].args)
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].endswith(" retry=1"))
        self.assertIn("keys=['duration_seconds', 'num_turns', 'response', 'status', 'usage']", warnings[0])
        self.assertNotIn("secret prompt", warnings[0])

    def test_empty_run_twice_returns_the_empty_answer(self):
        result, run, warnings = self._run(self._proc(self.EMPTY, self.EMPTY_STDERR),
                                          self._proc(self.EMPTY, self.EMPTY_STDERR))
        self.assertEqual(run.call_count, 2)
        self.assertNotIn("structured_output", result)
        self.assertEqual(result["usage"]["input_tokens"], 0)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(warnings[0].endswith(" retry=1"))
        self.assertNotIn("retry=", warnings[1])

    def test_answer_after_model_ran_is_not_retried(self):
        stdout = '{"status":"SUCCESS","response":"prose","usage":{"input_tokens":57,"output_tokens":3}}'
        result, run, warnings = self._run(self._proc(stdout, self.EMPTY_STDERR))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["response"], "prose")
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("retry=", warnings[0])

    def test_empty_run_without_usage_is_recognised_by_stderr(self):
        result, run, _ = self._run(self._proc('{"status":"SUCCESS","response":""}', self.EMPTY_STDERR),
                                   self._proc(self.GOOD))
        self.assertEqual(run.call_count, 2)
        self.assertIn("structured_output", result)

    def test_retry_gets_only_the_time_left(self):
        with patch("executor.time.monotonic", side_effect=[1000.0, 1040.0]):
            _, run, _ = self._run(self._proc(self.EMPTY, self.EMPTY_STDERR), self._proc(self.GOOD),
                                  timeout_seconds=100)
        self.assertEqual([c.kwargs["timeout"] for c in run.call_args_list], [100, 60])

    def test_no_retry_when_no_time_is_left(self):
        with patch("executor.time.monotonic", side_effect=[1000.0, 1099.5]):
            result, run, _ = self._run(self._proc(self.EMPTY, self.EMPTY_STDERR), timeout_seconds=100)
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("structured_output", result)


class TestWorkerSpread(unittest.TestCase):
    """The router spreads calls: fewer calls in flight first, then the higher 5h quota."""

    def _make(self, statuses):
        app = Flask(__name__)
        bp = create_router_blueprint([s.target for s in statuses], default_model="Gemini 4 Hydrogen (Low)")
        app.register_blueprint(bp)
        by_host = {s.target.clean_host: s for s in statuses}
        poll = patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: by_host[w.clean_host])
        return app, bp, poll

    @staticmethod
    def _ok(url):
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b'{"status": "SUCCESS"}'
        resp.headers = {"Content-Type": "application/json"}
        return resp

    @staticmethod
    def _equal_workers(n, five_hour=0.9):
        return [
            WorkerStatus(target=WorkerTarget(f"w{i}.example.com", "u", "p"), is_online=True,
                         status_code=200, gemini_weekly=1.0, gemini_5h=five_hour)
            for i in range(1, n + 1)
        ]

    def test_concurrent_calls_go_to_different_workers(self):
        statuses = self._equal_workers(5)
        statuses[0].gemini_5h = 0.95  # the stale quota makes w1 the best pick for every call
        app, bp, poll = self._make(statuses)
        barrier = threading.Barrier(3, timeout=5)
        hosts = []

        def mock_post(url, **kwargs):
            hosts.append(url.split("//")[1].split("/")[0])
            barrier.wait()  # all three calls are in flight at once
            return self._ok(url)

        results = []
        with poll, patch("requests.post", side_effect=mock_post):
            threads = [
                threading.Thread(target=lambda: results.append(
                    app.test_client().post("/router/chat", json={"prompt": "p"}).status_code))
                for _ in range(3)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)
        self.assertEqual(results, [200, 200, 200])
        self.assertEqual(len(set(hosts)), 3, hosts)

    def test_without_calls_in_flight_the_higher_quota_wins(self):
        statuses = self._equal_workers(2)
        statuses[0].gemini_5h = 0.9
        statuses[1].gemini_5h = 0.5
        app, bp, poll = self._make(statuses)
        client = app.test_client()
        with poll, patch("requests.post", side_effect=lambda url, **kw: self._ok(url)):
            routed = [client.post("/router/chat", json={"prompt": "p"}).headers["X-Routed-Worker"]
                      for _ in range(3)]
        self.assertEqual(routed, ["w1.example.com"] * 3)

    def test_single_eligible_worker_is_used_repeatedly(self):
        statuses = self._equal_workers(2)
        statuses[1].gemini_weekly = 0.0
        app, bp, poll = self._make(statuses)
        client = app.test_client()
        with poll, patch("requests.post", side_effect=lambda url, **kw: self._ok(url)):
            routed = [client.post("/router/chat", json={"prompt": "p"}).headers["X-Routed-Worker"]
                      for _ in range(3)]
        self.assertEqual(routed, ["w1.example.com"] * 3)

    def test_inflight_returns_to_zero_after_timeout(self):
        app, bp, poll = self._make(self._equal_workers(3))
        with poll, patch("requests.post", side_effect=requests.exceptions.Timeout("slow")):
            res = app.test_client().post("/router/chat", json={"prompt": "p"})
        self.assertEqual(res.status_code, 502)
        self.assertIn("network error", res.get_json()["worker_error"])
        self.assertEqual(list(bp.worker_load.inflight.values()), [0])  # one attempt, released

    def test_inflight_returns_to_zero_after_unexpected_exception(self):
        app, bp, poll = self._make(self._equal_workers(2))
        with poll, patch("requests.post", side_effect=RuntimeError("boom")):
            res = app.test_client().post("/router/chat", json={"prompt": "p"})
        self.assertEqual(res.status_code, 500)
        self.assertEqual(sum(bp.worker_load.inflight.values()), 0)
        self.assertEqual(len(bp.worker_load.inflight), 1)

class TestRouterFallbackShape(unittest.TestCase):
    """The fallback answers like a worker: json_schema in, structured_output out, own effort and time budget."""

    SCHEMA = {"type": "object", "additionalProperties": False, "required": ["configs", "notes"],
              "properties": {"configs": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["a"],
                  "properties": {"a": {"type": "number"}}}},
                  "notes": {"type": "string"}}}

    def _call(self, body):
        w1 = WorkerTarget("w1.example.com", "u", "p")
        fb = FallbackConfig(api_key="sk-test", model="gpt-6-luna", reasoning_effort="high", timeout=600)
        app = Flask(__name__)
        app.register_blueprint(create_router_blueprint([w1], default_model="Gemini 4 Hydrogen (Low)",
                                                       fallback_config=fb))
        status = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=1.0)
        calls = []

        def mock_post(url, **kwargs):
            calls.append((url, kwargs))
            if "w1.example.com" in url:
                raise requests.exceptions.Timeout("worker too slow")
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "id": "chatcmpl-1", "model": "gpt-6-luna",
                "choices": [{"message": {"content": '{"configs": [{"a": 1}], "notes": "n"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                          "prompt_tokens_details": {"cached_tokens": 4}},
            }
            return resp

        with patch("router.poll_worker_limits", return_value=status), \
                patch("requests.post", side_effect=mock_post):
            res = app.test_client().post("/router/chat", json=body)
        fallback_calls = [kw for url, kw in calls if "openai.com" in url]
        self.assertEqual(len(fallback_calls), 1)
        return res, fallback_calls[0]

    def test_json_schema_reaches_openai_and_structured_output_returns(self):
        res, call = self._call({"prompt": "p", "model": "Gemini 4 Hydrogen (Medium)", "json_schema": self.SCHEMA})
        self.assertEqual(call["json"]["response_format"], {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": self.SCHEMA, "strict": True}})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["X-Routed-Worker"], "openai-fallback")
        data = res.get_json()
        self.assertEqual(data["structured_output"], {"configs": [{"a": 1}], "notes": "n"})
        self.assertEqual(data["usage"]["cache_read_tokens"], 4)

    def test_fallback_effort_is_config_high_for_gemini_medium(self):
        res, call = self._call({"prompt": "p", "model": "Gemini 4 Hydrogen (Medium)", "effort": "medium"})
        self.assertEqual(call["json"]["reasoning_effort"], "high")
        self.assertEqual(call["json"]["model"], "gpt-6-luna")

    def test_fallback_gets_its_own_full_timeout(self):
        res, call = self._call({"prompt": "p", "model": "Gemini 4 Hydrogen (Medium)", "timeout": 30})
        self.assertEqual(call["timeout"], 600)

    def test_non_strict_schema_is_refused_before_any_call(self):
        loose = {"type": "object", "properties": {"notes": {"type": "string"}, "x": {"type": "number"}},
                 "required": ["notes"]}
        self.assertFalse(schema_is_strict_compatible(loose))
        self.assertTrue(schema_is_strict_compatible(self.SCHEMA))
        nested_loose = {"type": "object", "additionalProperties": False, "required": ["c"],
                        "properties": {"c": {"type": "array", "items": {"type": "object",
                                                                        "properties": {"a": {}}}}}}
        self.assertFalse(schema_is_strict_compatible(nested_loose))
        app = Flask(__name__)
        app.register_blueprint(create_router_blueprint([WorkerTarget("w1.example.com", "u", "p")],
                                                       default_model="Gemini 4 Hydrogen (Low)",
                                                       fallback_config=FallbackConfig(api_key="sk-test")))
        with patch("requests.post") as post, patch("router.poll_worker_limits") as poll:
            res = app.test_client().post("/router/chat", json={"prompt": "p", "json_schema": loose})
        self.assertEqual(res.status_code, 400)
        self.assertIn("strict", res.get_json()["error"])
        post.assert_not_called()
        poll.assert_not_called()

    def test_strict_schema_is_always_sent_strict(self):
        res, call = self._call({"prompt": "p", "json_schema": self.SCHEMA})
        self.assertIs(call["json"]["response_format"]["json_schema"]["strict"], True)

    def test_non_json_answer_to_json_schema_is_an_error(self):
        cfg = FallbackConfig(api_key="sk-test")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": "not json"}}]}
        with patch("fallback.requests.post", return_value=resp):
            with self.assertRaises(FallbackError):
                call_openai_fallback("p", cfg, json_schema=self.SCHEMA)


class TestWorkerEmptyStructuredOutput(unittest.TestCase):
    """A 2xx worker answer without a structured_output the schema accepts is a refusal of that worker."""

    SCHEMA = TestRouterFallbackShape.SCHEMA
    GOOD = {"configs": [{"a": 1}], "notes": "n"}

    def _run(self, answers, body=None, fallback=True):
        """answers: host -> worker JSON body (HTTP 200). w1 has the highest 5h quota, then w2, w3."""
        statuses = [
            WorkerStatus(target=WorkerTarget(f"w{i}.example.com", "u", "p"), is_online=True,
                         status_code=200, gemini_weekly=1.0, gemini_5h=1.0 - i / 10)
            for i in range(1, len(answers) + 1)
        ]
        by_host = {s.target.clean_host: s for s in statuses}
        fb = FallbackConfig(api_key="sk-test", model="gpt-6-luna", reasoning_effort="high", timeout=600)
        app = Flask(__name__)
        bp = create_router_blueprint([s.target for s in statuses], default_model="Gemini 4 Hydrogen (Low)",
                                     fallback_config=fb if fallback else None)
        app.register_blueprint(bp)
        posted = []

        def mock_post(url, **kwargs):
            host = url.split("//")[1].split("/")[0]
            posted.append(host)
            resp = MagicMock()
            resp.status_code = 200
            resp.content = json.dumps(answers[host]).encode()
            resp.headers = {"Content-Type": "application/json"}
            return resp

        fb_result = {"status": "SUCCESS", "source": "openai-fallback", "structured_output": self.GOOD}
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: by_host[w.clean_host]), \
                patch("requests.post", side_effect=mock_post), \
                patch("router.call_openai_fallback", return_value=fb_result) as fb_mock, \
                self.assertLogs("llm-router.router", level="INFO") as logs:
            res = app.test_client().post("/router/chat", json=body or {"prompt": "p", "json_schema": self.SCHEMA})
        self.assertEqual(sum(bp.worker_load.inflight.values()), 0)
        refusals = [line for line in logs.output if "without a usable answer" in line]
        return res, posted, fb_mock, refusals

    def test_empty_success_goes_straight_to_fallback(self):
        res, posted, fb_mock, refusals = self._run({
            "w1.example.com": {"status": "SUCCESS", "response": ""},
            "w2.example.com": {"status": "SUCCESS", "structured_output": self.GOOD},
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["X-Routed-Worker"], "openai-fallback")
        self.assertEqual(res.get_json()["structured_output"], self.GOOD)
        self.assertEqual(posted, ["w1.example.com"])
        fb_mock.assert_called_once()
        self.assertEqual(fb_mock.call_args.kwargs["json_schema"], self.SCHEMA)
        self.assertEqual(len(refusals), 1)
        self.assertIn("w1.example.com", refusals[0])
        self.assertIn("'SUCCESS'", refusals[0])
        self.assertIn("no structured_output", refusals[0])

    def test_structured_output_failing_the_schema_goes_straight_to_fallback(self):
        res, posted, fb_mock, refusals = self._run({
            "w1.example.com": {"status": "SUCCESS", "structured_output": {"configs": [{"a": "x"}], "notes": "n"}},
            "w2.example.com": {"status": "SUCCESS", "structured_output": self.GOOD},
        })
        self.assertEqual(res.headers["X-Routed-Worker"], "openai-fallback")
        self.assertEqual(posted, ["w1.example.com"])
        fb_mock.assert_called_once()
        self.assertIn("fails json_schema at configs/0/a", refusals[0])

    def test_empty_success_without_fallback_is_502(self):
        res, posted, fb_mock, refusals = self._run(
            {"w1.example.com": {"status": "SUCCESS"},
             "w2.example.com": {"status": "SUCCESS", "structured_output": self.GOOD}}, fallback=False)
        self.assertEqual(res.status_code, 502)
        self.assertIn("w1.example.com", res.get_json()["worker_error"])
        self.assertIn("no structured_output", res.get_json()["worker_error"])
        self.assertEqual(posted, ["w1.example.com"])
        fb_mock.assert_not_called()

    def test_text_request_without_schema_is_unchanged(self):
        res, posted, fb_mock, refusals = self._run(
            {"w1.example.com": {"status": "SUCCESS", "response": "text"},
             "w2.example.com": {"status": "SUCCESS", "response": "other"}},
            body={"prompt": "p"})
        self.assertEqual(res.headers["X-Routed-Worker"], "w1.example.com")
        self.assertEqual(posted, ["w1.example.com"])
        self.assertEqual(refusals, [])

    def test_invalid_json_schema_is_refused_before_any_call(self):
        bad = {"type": "object", "additionalProperties": False, "required": [], "properties": {}, "minProperties": "x"}
        self.assertTrue(schema_is_strict_compatible(bad))
        app = Flask(__name__)
        app.register_blueprint(create_router_blueprint([WorkerTarget("w1.example.com", "u", "p")],
                                                       default_model="Gemini 4 Hydrogen (Low)"))
        with patch("requests.post") as post, patch("router.poll_worker_limits") as poll:
            res = app.test_client().post("/router/chat", json={"prompt": "p", "json_schema": bad})
        self.assertEqual(res.status_code, 400)
        self.assertIn("not a valid JSON Schema", res.get_json()["error"])
        post.assert_not_called()
        poll.assert_not_called()

    def test_unresolvable_ref_is_refused_before_any_call(self):
        app = Flask(__name__)
        app.register_blueprint(create_router_blueprint([WorkerTarget("w1.example.com", "u", "p")],
                                                       default_model="Gemini 4 Hydrogen (Low)"))
        for ref in ("#/$defs/nope", "https://example.com/schema.json", "#/anyOf/x",
                    "urn:llm-router:request#/$defs/n"):
            bad = {"type": "object", "additionalProperties": False, "required": ["x"],
                   "properties": {"x": {"$ref": ref}}, "anyOf": [{"type": "object", "additionalProperties": False, "required": [], "properties": {}}],
                   "$defs": {"n": {"type": "number"}}}
            with patch("requests.post") as post, patch("router.poll_worker_limits") as poll:
                res = app.test_client().post("/router/chat", json={"prompt": "p", "json_schema": bad})
            self.assertEqual(res.status_code, 400, ref)
            self.assertIn("$ref", res.get_json()["error"])
            post.assert_not_called()
            poll.assert_not_called()

    def test_resolvable_ref_validates_the_answer(self):
        schema = {"type": "object", "additionalProperties": False, "required": ["x"],
                  "properties": {"x": {"$ref": "#/$defs/num"}}, "$defs": {"num": {"type": "number"}}}
        res, posted, fb_mock, refusals = self._run({
            "w1.example.com": {"status": "SUCCESS", "structured_output": {"x": "str"}},
        }, body={"prompt": "p", "json_schema": schema})
        self.assertEqual(res.headers["X-Routed-Worker"], "openai-fallback")
        self.assertIn("fails json_schema at x", refusals[0])
        res, posted, fb_mock, refusals = self._run({
            "w1.example.com": {"status": "SUCCESS", "structured_output": {"x": 2}},
        }, body={"prompt": "p", "json_schema": schema})
        self.assertEqual(res.headers["X-Routed-Worker"], "w1.example.com")
        self.assertEqual(refusals, [])

    def test_schema_that_breaks_validation_is_a_refusal_not_500(self):
        schema = {"type": "object", "additionalProperties": False, "required": ["x"],
                  "properties": {"x": {"$ref": "#/required"}}}
        res, posted, fb_mock, refusals = self._run({
            "w1.example.com": {"status": "SUCCESS", "structured_output": {"x": 1}},
            "w2.example.com": {"status": "SUCCESS", "structured_output": {"x": 1}},
        }, body={"prompt": "p", "json_schema": schema})
        self.assertEqual(res.headers["X-Routed-Worker"], "openai-fallback")
        self.assertEqual(posted, ["w1.example.com"])
        self.assertEqual(len(refusals), 1)
        self.assertIn("json_schema validation failed", refusals[0])

    def test_deeply_nested_worker_body_is_a_refusal(self):
        from router import structured_output_refusal
        from jsonschema import Draft202012Validator
        status, reason = structured_output_refusal(b"[" * 200000, Draft202012Validator(self.SCHEMA))
        self.assertEqual(reason, "body is not JSON")


class _RefusalHarness:
    """Two workers behind a router; the hosts in `self.refusing` answer HTTP 502 with `refusal_body` (else ELIGIBILITY)."""

    ELIGIBILITY = ('{"error": "agy failed", "details": {"returncode": 1, "stderr": '
                   '"error: Eligibility check failed: Your current account is not eligible"}}')

    AUTH = {"Authorization": "Basic " + base64.b64encode(b"admin:adminpass").decode("ascii")}

    def setUp(self):
        self.w1 = WorkerTarget("w1.example.com", "u", "secretpass")
        self.w2 = WorkerTarget("w2.example.com", "u", "secretpass")
        # w1 always has the higher quota, so without a cooldown it is picked every time.
        self.statuses = {
            "w1.example.com": WorkerStatus(target=self.w1, is_online=True, status_code=200,
                                           gemini_weekly=1.0, gemini_5h=0.95),
            "w2.example.com": WorkerStatus(target=self.w2, is_online=True, status_code=200,
                                           gemini_weekly=1.0, gemini_5h=0.50),
        }
        self.now = 1_800_000_000.0
        self.refusing = {"w1.example.com"}
        self.posted = []
        self.fb_result = {"status": "SUCCESS", "response": "From fallback", "source": "openai-fallback"}

    def _app(self, workers=None, fallback=True):
        from app import create_app
        cfg = AppConfig(
            is_worker=False, is_router=True, port=8799, user="admin", password="adminpass",
            default_model="Gemini 4 Hydrogen (High)",
            workers=workers or [self.w1, self.w2],
            fallback=FallbackConfig(api_key="sk-test") if fallback else None,
        )
        app = create_app(cfg)
        app.blueprints["router"].refusal_cooldown.clock = lambda: self.now
        return app

    def _post(self, url, **kwargs):
        self.posted.append(url)
        m = MagicMock()
        host = url.split("/")[2]
        if host in self.refusing:
            m.status_code = 502
            m.text = getattr(self, "refusal_body", {}).get(host, self.ELIGIBILITY)
        else:
            m.status_code = 200
            m.content = b'{"status": "SUCCESS", "response": "From worker"}'
            m.headers = {"Content-Type": "application/json"}
        return m

    def _chat(self, app):
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]), \
                patch("requests.post", side_effect=self._post), \
                patch("router.call_openai_fallback", return_value=self.fb_result):
            res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
        return res.headers.get("X-Routed-Worker")


class TestRefusalCooldown(_RefusalHarness, unittest.TestCase):
    """A worker that refused a call is left out of selection for REFUSAL_COOLDOWN_SECONDS."""

    def test_refused_worker_is_skipped_on_next_selection(self):
        app = self._app()
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(self._chat(app), "w2.example.com")
        self.assertEqual(self._chat(app), "w2.example.com")
        self.assertEqual(self.posted, ["https://w1.example.com/chat", "https://w2.example.com/chat",
                                       "https://w2.example.com/chat"])

    def test_worker_returns_after_cooldown_and_refusal_renews_it(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self._chat(app)
        self.now += REFUSAL_COOLDOWN_SECONDS - 1
        self.assertEqual(self._chat(app), "w2.example.com")
        self.now += 1
        # The cooldown is over: w1 gets one probe call, refuses again and is left out again.
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(self.posted[-1], "https://w1.example.com/chat")
        self.assertEqual(self._chat(app), "w2.example.com")

    def test_success_clears_the_record(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self._chat(app)
        self.now += REFUSAL_COOLDOWN_SECONDS
        self.refusing.clear()
        self.assertEqual(self._chat(app), "w1.example.com")
        self.assertEqual(app.blueprints["router"].refusal_cooldown.active(), [])
        self.assertEqual(self._chat(app), "w1.example.com")

    def test_read_timeout_does_not_start_a_cooldown(self):
        app = self._app()
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]), \
                patch("requests.post", side_effect=requests.exceptions.ReadTimeout("timed out")), \
                patch("router.call_openai_fallback", return_value=self.fb_result):
            res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
        self.assertEqual(res.headers.get("X-Routed-Worker"), "openai-fallback")
        self.assertEqual(app.blueprints["router"].refusal_cooldown.active(), [])

    def test_connection_error_starts_a_cooldown(self):
        app = self._app()
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]), \
                patch("requests.post", side_effect=requests.exceptions.ConnectionError("refused")), \
                patch("router.call_openai_fallback", return_value=self.fb_result):
            app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
        active = app.blueprints["router"].refusal_cooldown.active()
        self.assertEqual([a["host"] for a in active], ["w1.example.com"])
        self.assertTrue(active[0]["reason"].startswith("network error: "))

    def test_all_in_cooldown_goes_to_fallback_without_calling_a_worker(self):
        app = self._app()
        self.refusing.add("w2.example.com")
        self._chat(app)
        self._chat(app)
        self.assertEqual(len(self.posted), 2)
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(len(self.posted), 2)

    def test_all_in_cooldown_without_fallback_is_503(self):
        app = self._app(workers=[self.w1], fallback=False)
        self._chat(app)
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]), \
                patch("requests.post", side_effect=self._post):
            res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
        self.assertEqual(res.status_code, 503)
        self.assertEqual(len(self.posted), 1)

    def test_health_is_degraded_with_reason_and_returns_to_ok(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        client = app.test_client()
        data = client.get("/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["workers_in_cooldown"], [])
        self._chat(app)
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["workers_in_cooldown"], [{
            "host": "w1.example.com",
            "since": "2027-01-15T08:00:00Z",
            "until": "2027-01-15T08:15:00Z",
            "reason": "HTTP 502: error: Eligibility check failed: Your current account is not eligible",
        }])
        self.assertNotIn("secretpass", res.get_data(as_text=True))
        self.now += REFUSAL_COOLDOWN_SECONDS
        data = client.get("/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["workers_in_cooldown"], [])

    def test_health_reason_is_cut_to_200_characters(self):
        app = self._app()
        self.ELIGIBILITY = "x" * 1000
        self._chat(app)
        reason = app.test_client().get("/health").get_json()["workers_in_cooldown"][0]["reason"]
        self.assertEqual(reason, "HTTP 502: " + "x" * 200)

    def test_worker_instance_health_has_no_router_fields(self):
        from app import create_app
        cfg = AppConfig(is_worker=True, is_router=False, port=8799, user="admin", password="adminpass")
        with patch("app.resolve_agy_binary", return_value="/usr/bin/agy"), patch("app.LimitsTracker"):
            app = create_app(cfg)
        self.assertEqual(app.test_client().get("/health").get_json(),
                         {"status": "ok", "is_worker": True, "is_router": False})


class TestQuotaExhaustedRefusal(_RefusalHarness, unittest.TestCase):
    """A refusal saying the account quota is exhausted keeps the worker out until the reset, without degrading /health."""

    # The body agy's worker returns on falkenstein, 04.12.2026 (stderr shortened after the AGY_ERROR line).
    QUOTA = json.dumps({"details": {"returncode": 3, "stderr": (
        "error: Individual quota reached. Please upgrade your subscription to increase your limits. "
        "Resets in 100h25m19s.\nAGY_ERROR: {\"short_error\":\"RESOURCE_EXHAUSTED (code 429): Individual quota "
        "reached.\",\"status\":\"RESOURCE_EXHAUSTED\"}")}, "error": "agy failed"})
    RESET = 100 * 3600 + 25 * 60 + 19

    def setUp(self):
        super().setUp()
        self.refusal_body = {"w1.example.com": self.QUOTA, "w2.example.com": self.QUOTA}

    def test_exhausted_refusal_is_out_until_reset_and_not_degraded(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        client = app.test_client()
        self.assertEqual(self._chat(app), "openai-fallback")
        res = client.get("/health")
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["workers_in_cooldown"], [])
        self.assertIs(data["fallback_only"], False)
        self.assertEqual(data["workers_exhausted"], [{
            "host": "w1.example.com",
            "since": "2027-01-15T08:00:00Z",
            "until": "2027-01-19T12:25:19Z",
            "reason": ("HTTP 502: error: Individual quota reached. Please upgrade your subscription to increase "
                       "your limits. Resets in 100h25m19s.\nAGY_ERROR: {\"short_error\":\"RESOURCE_EXHAUSTED "
                       "(code 429): Individual quota reached.\",\"status\":\"RESOURCE_EXHAUSTED\"}")[:210],
        }])
        self.assertNotIn("secretpass", res.get_data(as_text=True))
        # Past the ordinary 15-minute cooldown and up to one second before the reset, w1 takes no call.
        self.now += REFUSAL_COOLDOWN_SECONDS
        self.assertEqual(self._chat(app), "w2.example.com")
        self.now += self.RESET - REFUSAL_COOLDOWN_SECONDS - 1
        self.assertEqual(self._chat(app), "w2.example.com")
        self.assertEqual(self.posted.count("https://w1.example.com/chat"), 1)
        self.assertEqual(client.get("/health").get_json()["status"], "ok")

    def test_worker_returns_after_the_reset(self):
        app = self._app()
        self._chat(app)
        self.now += self.RESET
        self.refusing.clear()
        self.assertEqual(self._chat(app), "w1.example.com")
        data = app.test_client().get("/health").get_json()
        self.assertEqual(data["workers_exhausted"], [])
        self.assertEqual(data["status"], "ok")

    def test_ordinary_refusal_still_cools_down_15_minutes_and_degrades(self):
        app = self._app()
        self.refusal_body = {}
        self._chat(app)
        data = app.test_client().get("/health").get_json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["workers_exhausted"], [])
        self.assertEqual([(c["host"], c["since"], c["until"]) for c in data["workers_in_cooldown"]],
                         [("w1.example.com", "2027-01-15T08:00:00Z", "2027-01-15T08:15:00Z")])
        self.assertIs(data["fallback_only"], False)

    def test_all_exhausted_is_fallback_only_and_degraded_until_one_resets(self):
        app = self._app()
        client = app.test_client()
        self.refusing.add("w2.example.com")
        self.refusal_body["w2.example.com"] = self.QUOTA.replace("100h25m19s", "2h")
        self._chat(app)
        self.assertEqual(client.get("/health").get_json()["status"], "ok")
        self._chat(app)
        data = client.get("/health").get_json()
        self.assertEqual(data["status"], "degraded")
        self.assertIs(data["fallback_only"], True)
        self.assertEqual([c["host"] for c in data["workers_exhausted"]], ["w1.example.com", "w2.example.com"])
        self.assertEqual(data["workers_in_cooldown"], [])
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(len(self.posted), 2)
        self.now += 2 * 3600
        data = client.get("/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIs(data["fallback_only"], False)
        self.assertEqual([c["host"] for c in data["workers_exhausted"]], ["w1.example.com"])

    def test_unnamed_reset_uses_the_default_and_is_logged(self):
        from router import QUOTA_EXHAUSTED_DEFAULT_SECONDS
        self.assertEqual(QUOTA_EXHAUSTED_DEFAULT_SECONDS, 3600)
        self.refusal_body["w1.example.com"] = "error: RESOURCE_EXHAUSTED (code 429)"
        app = self._app()
        with self.assertLogs("llm-router.router", level="WARNING") as logs:
            self._chat(app)
        self.assertTrue(any("names no reset time" in line and "3600 s" in line for line in logs.output))
        exhausted = app.test_client().get("/health").get_json()["workers_exhausted"]
        self.assertEqual(exhausted[0]["until"], "2027-01-15T09:00:00Z")

    def test_background_poll_neither_flags_nor_clears_an_exhausted_worker(self):
        # The exhausted account's /limits still answers with 5h quota left: the poll changes nothing.
        app = self._app()
        self._chat(app)
        poller = app.blueprints["router"].worker_poller
        poller.clock = lambda: self.now
        for _ in range(4):
            self.now += 60
            with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]):
                poller.run_cycle()
        data = app.test_client().get("/health").get_json()
        self.assertEqual(data["workers_offline"], [])
        self.assertEqual([c["host"] for c in data["workers_exhausted"]], ["w1.example.com"])
        self.assertEqual(data["status"], "ok")


class TestModelNotRecognizedAlert(_RefusalHarness, unittest.TestCase):
    """A worker whose agy does not know the model it is sent is told once per worker and model, until it answers."""

    # The worker's body on falkenstein, 19.12.2026 22:04 UTC, after agy 1.6.1 renamed the model's display name.
    REJECTION = json.dumps({"error": "agy failed", "details": {"returncode": 1, "stderr": (
        'error: invalid model selection (--model "Gemini 4 Hydrogen (Medium)" --effort ""): model Gemini 4 '
        'Hydrogen (Medium) is not recognized as a known model or custom model in settings')}})

    def setUp(self):
        super().setUp()
        self.refusal_body = {"w1.example.com": self.REJECTION}
        self.sent = []

    def _app(self, workers=None, fallback=True):
        app = super()._app(workers=workers, fallback=fallback)
        app.blueprints["router"].alerts.send = self.sent.append
        return app

    def _model_alerts(self):
        return [m for m in self.sent if "does not recognize the model" in m]

    def test_not_recognized_sends_exactly_one_alert(self):
        app = self._app()
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(len(self.sent), 1)
        text = self.sent[0]
        self.assertIn("worker w1.example.com does not recognize the model", text)
        self.assertIn("Model: Gemini 4 Hydrogen (Medium)", text)
        self.assertIn("is not recognized as a known model", text)
        self.assertIn("run `agy models` on the node and set the stable model code in default_model", text)
        self.assertNotIn("secretpass", text)
        # The worker still gets the ordinary cooldown.
        self.assertEqual([c["host"] for c in app.blueprints["router"].refusal_cooldown.active()], ["w1.example.com"])

    def test_repeat_rejection_sends_no_second_alert(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self._chat(app)
        for _ in range(3):
            self.now += REFUSAL_COOLDOWN_SECONDS
            self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(self.posted.count("https://w1.example.com/chat"), 4)
        self.assertEqual(len(self._model_alerts()), 1)

    def test_worker_answer_rearms_the_latch(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self._chat(app)
        self.now += REFUSAL_COOLDOWN_SECONDS
        self.refusing.clear()
        self.assertEqual(self._chat(app), "w1.example.com")
        self.assertEqual(len(self._model_alerts()), 1)
        self.refusing.add("w1.example.com")
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(len(self._model_alerts()), 2)

    def test_another_worker_answering_does_not_rearm(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self._chat(app)
        self.assertEqual(self._chat(app), "w2.example.com")
        self.now += REFUSAL_COOLDOWN_SECONDS
        self._chat(app)
        self.assertEqual(len(self._model_alerts()), 1)

    def test_each_worker_and_model_name_is_told_once(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        self.refusing.add("w2.example.com")
        self.refusal_body["w2.example.com"] = self.REJECTION
        self._chat(app)
        self._chat(app)
        self.assertEqual(len(self._model_alerts()), 2)
        self.now += REFUSAL_COOLDOWN_SECONDS
        self.refusal_body["w1.example.com"] = self.REJECTION.replace("(Medium)", "(High)")
        self._chat(app)
        alerts = self._model_alerts()
        self.assertEqual(len(alerts), 3)
        self.assertIn("Model: Gemini 4 Hydrogen (High)", alerts[2])

    def test_other_refusals_send_no_model_alert(self):
        app = self._app()
        self.refusal_body = {}
        self._chat(app)
        self.assertEqual(self.sent, [])

    def test_rejection_text_is_redacted(self):
        app = self._app()
        self.refusal_body["w1.example.com"] = json.dumps({"error": "agy failed", "details": {"stderr": (
            'error: invalid model selection (--model "m1" --effort ""): model m1 is not recognized as a known model '
            "api_key=sk-proj-abcdefghijklmnop Authorization: Bearer abc.def.ghi token=123456:XYZsecretvalue")}})
        self._chat(app)
        text = self.sent[0]
        self.assertIn("Model: m1", text)
        for leaked in ("sk-proj-abcdefghijklmnop", "abc.def.ghi", "XYZsecretvalue"):
            self.assertNotIn(leaked, text)

    def test_alert_is_logged_when_telegram_is_not_configured(self):
        app = super()._app()
        with self.assertLogs("llm-router.alerts", level="WARNING") as logs:
            self._chat(app)
        self.assertTrue(any("Telegram not configured" in line and "w1.example.com" in line for line in logs.output))


class TestFallbackOnlyAlert(_RefusalHarness, unittest.TestCase):
    """Calls going to the paid fallback because no worker can take them are told once until a worker answers."""

    def setUp(self):
        super().setUp()
        self.refusing = {"w1.example.com", "w2.example.com"}
        self.sent = []

    def _app(self, workers=None, fallback=True):
        app = super()._app(workers=workers, fallback=fallback)
        app.blueprints["router"].alerts.send = self.sent.append
        return app

    def test_no_free_worker_alerts_once_per_outage(self):
        from router import REFUSAL_COOLDOWN_SECONDS
        app = self._app()
        # Two refusals put both workers into cooldown; a refused call's own fallback is not the alert.
        self._chat(app)
        self._chat(app)
        self.assertEqual(self.sent, [])
        for _ in range(3):
            self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(len(self.sent), 1)
        text = self.sent[0]
        self.assertIn("calls go to the paid fallback (gpt-4o-mini)", text)
        self.assertIn("w1.example.com: refused a call, out until 2027-01-15T08:15:00Z", text)
        self.assertIn("w2.example.com: refused a call", text)
        # Recovery re-arms the latch: the next outage is told again.
        self.now += REFUSAL_COOLDOWN_SECONDS
        self.refusing.clear()
        self.assertEqual(self._chat(app), "w1.example.com")
        self.refusing = {"w1.example.com", "w2.example.com"}
        self.now += REFUSAL_COOLDOWN_SECONDS
        self._chat(app)
        self._chat(app)
        self._chat(app)
        self._chat(app)
        self.assertEqual(len(self.sent), 2)

    def test_offline_and_quota_states_are_named(self):
        app = self._app()
        self.statuses["w1.example.com"] = WorkerStatus(target=self.w1, is_online=False, status_code=None)
        self.statuses["w2.example.com"] = WorkerStatus(target=self.w2, is_online=True, status_code=200,
                                                       gemini_weekly=1.0, gemini_5h=0.0)
        self.assertEqual(self._chat(app), "openai-fallback")
        self.assertEqual(self.posted, [])
        self.assertIn("Workers: w1.example.com: offline; w2.example.com: no gemini quota left", self.sent[0])

    def test_no_alert_without_fallback(self):
        app = self._app(workers=[self.w1], fallback=False)
        self._chat(app)
        with patch("router.poll_worker_limits", side_effect=lambda w, timeout=4.0: self.statuses[w.clean_host]), \
                patch("requests.post", side_effect=self._post):
            res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
        self.assertEqual(res.status_code, 503)
        self.assertEqual(self.sent, [])


class TestModelNotRecognizedParsing(unittest.TestCase):
    def test_names(self):
        from router import model_not_recognized
        self.assertEqual(model_not_recognized(
            'error: invalid model selection (--model "Gemini 4 Hydrogen (Medium)" --effort ""): model Gemini 4 '
            "Hydrogen (Medium) is not recognized as a known model or custom model in settings"),
            "Gemini 4 Hydrogen (Medium)")
        self.assertEqual(model_not_recognized("model foo-1 is not recognized as a known model"), "foo-1")
        self.assertEqual(model_not_recognized("error: invalid model selection"), "")
        # The raw JSON body escapes the quotes: the phrase still names the model.
        self.assertEqual(model_not_recognized(
            'invalid model selection (--model \\"X (Low)\\" --effort \\"\\"): model X (Low) is not recognized '
            "as a known model"), "X (Low)")
        self.assertIsNone(model_not_recognized("error: Eligibility check failed"))
        self.assertIsNone(model_not_recognized("error: Individual quota reached. Resets in 2h"))


class TestTelegramConfig(unittest.TestCase):
    BASE = {"is_worker": False, "is_router": True, "port": 8741, "user": "u", "password": "p",
            "default_model": "gemini-4-hydrogen-medium",
            "workers": [{"host": "w1.example.com", "user": "u", "password": "p"}]}
    TOKEN = "123456789:" + "A" * 35

    def _results(self, **extra):
        return [(lvl, msg) for lvl, msg in validate_config_data({**self.BASE, **extra}) if "elegram" in msg]

    def test_absent_is_a_warning(self):
        self.assertEqual([lvl for lvl, _ in self._results()], ["WARN"])

    def test_one_key_only_is_an_error(self):
        self.assertEqual(self._results(telegram_bot_token=self.TOKEN)[0][0], "ERROR")
        self.assertEqual(self._results(telegram_chat_id=-100123)[0][0], "ERROR")

    def test_invalid_values_are_errors_and_the_token_is_not_echoed(self):
        res = self._results(telegram_bot_token="YOUR_TELEGRAM_BOT_TOKEN", telegram_chat_id="me")
        self.assertEqual([lvl for lvl, _ in res], ["ERROR", "ERROR"])
        self.assertNotIn("YOUR_TELEGRAM_BOT_TOKEN", " ".join(msg for _, msg in res))

    def test_valid_keys_are_ok_and_loaded(self):
        res = self._results(telegram_bot_token=self.TOKEN, telegram_chat_id=-100123)
        self.assertEqual([lvl for lvl, _ in res], ["OK"])
        self.assertNotIn(self.TOKEN, res[0][1])
        import yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump({**self.BASE, "telegram_bot_token": self.TOKEN, "telegram_chat_id": -100123}, f)
        cfg = load_config(f.name)
        self.assertEqual((cfg.telegram.bot_token, cfg.telegram.chat_id), (self.TOKEN, "-100123"))
        self.assertNotIn(self.TOKEN, repr(cfg))
        from app import create_app
        self.assertIsNotNone(create_app(cfg).blueprints["router"].alerts.send)

    def test_send_posts_to_the_bot_api_and_hides_the_token_on_failure(self):
        from alerts import TelegramConfig, send_telegram
        cfg = TelegramConfig(bot_token=self.TOKEN, chat_id="-100123")
        ok = MagicMock(status_code=200)
        with patch("alerts.requests.post", return_value=ok) as post:
            self.assertTrue(send_telegram(cfg, "hello"))
        self.assertEqual(post.call_args[0][0], f"https://api.telegram.org/bot{self.TOKEN}/sendMessage")
        self.assertEqual(post.call_args[1]["json"]["chat_id"], "-100123")
        self.assertEqual(post.call_args[1]["json"]["text"], "hello")
        err = requests.exceptions.ConnectionError(f"Max retries with url: /bot{self.TOKEN}/sendMessage")
        with patch("alerts.requests.post", side_effect=err), \
                self.assertLogs("llm-router.alerts", level="ERROR") as logs:
            self.assertFalse(send_telegram(cfg, "hello"))
        self.assertNotIn(self.TOKEN.split(":")[1], " ".join(logs.output))


class TestQuotaExhaustionParsing(unittest.TestCase):
    def test_reset_time_parts(self):
        from router import quota_exhaustion
        cases = {
            "Individual quota reached. Resets in 100h25m19s.": (361519, True),
            "Individual quota reached. Resets in 45m.": (2700, True),
            "Individual quota reached. Resets in 2h": (7200, True),
            "RESOURCE_EXHAUSTED: Resets in 1d2h3m4s": (93784, True),
            "RESOURCE_EXHAUSTED: Resets in 30s": (30, True),
            "RESOURCE_EXHAUSTED (code 429)": (3600, False),
            "Individual quota reached. Resets in soon": (3600, False),
            "Individual quota reached. Resets in 900h": (7 * 24 * 3600, True),
        }
        for text, expected in cases.items():
            self.assertEqual(quota_exhaustion(text), expected, text)

    def test_other_refusals_are_not_exhaustion(self):
        from router import quota_exhaustion
        self.assertIsNone(quota_exhaustion("error: Eligibility check failed: Resets in 2h"))
        self.assertIsNone(quota_exhaustion("HTTP 429 Too Many Requests"))


class TestWorkerPoller(unittest.TestCase):
    """The router's background poll of its workers: three failed polls in a row flag a worker offline."""

    def setUp(self):
        from app import create_app
        self.w1 = WorkerTarget("w1.example.com", "u", "secretpass")
        self.w2 = WorkerTarget("w2.example.com", "u", "secretpass")
        self.now = 1_800_000_000.0
        self.down = {}  # clean_host -> error text of its failing poll
        cfg = AppConfig(
            is_worker=False, is_router=True, port=8799, user="admin", password="adminpass",
            default_model="Gemini 4 Hydrogen (High)", workers=[self.w1, self.w2],
        )
        self.app = create_app(cfg)
        self.poller = self.app.blueprints["router"].worker_poller
        self.poller.clock = lambda: self.now
        self.poller.started_at = self.now

    def _poll(self, worker, timeout=4.0):
        if worker.clean_host in self.down:
            return WorkerStatus(target=worker, is_online=False, error=self.down[worker.clean_host])
        return WorkerStatus(target=worker, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=0.9)

    def _cycle(self, advance=60):
        self.now += advance
        with patch("router.poll_worker_limits", side_effect=self._poll):
            self.poller.run_cycle()

    def _health(self):
        return self.app.test_client().get("/health").get_json()

    def test_poller_is_not_started_by_create_app(self):
        self.assertIsNone(self.poller.thread)

    def test_health_after_a_clean_cycle(self):
        self._cycle()
        self.assertEqual(self._health(), {
            "status": "ok", "is_worker": False, "is_router": True,
            "workers_in_cooldown": [], "workers_offline": [], "workers_total": 2,
            "last_poll": "2027-01-15T08:01:00Z", "workers_exhausted": [], "fallback_only": False,
        })

    def test_one_or_two_failed_polls_do_not_flag(self):
        self.down["w1.example.com"] = "HTTP 503: down"
        self._cycle()
        self._cycle()
        data = self._health()
        self.assertEqual(data["workers_offline"], [])
        self.assertEqual(data["status"], "ok")

    def test_three_failed_polls_flag_with_reason_and_first_failure_time(self):
        from router import WORKER_OFFLINE_AFTER_FAILED_POLLS
        self.assertEqual(WORKER_OFFLINE_AFTER_FAILED_POLLS, 3)
        self.down["w1.example.com"] = "HTTPSConnectionPool: Max retries exceeded " + "x" * 500
        for _ in range(3):
            self._cycle()
        res = self.app.test_client().get("/health")
        data = res.get_json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["workers_offline"], [{
            "host": "w1.example.com",
            "since": "2027-01-15T08:01:00Z",
            "reason": ("HTTPSConnectionPool: Max retries exceeded " + "x" * 500)[:200],
        }])
        self.assertEqual(data["last_poll"], "2027-01-15T08:03:00Z")
        self.assertNotIn("secretpass", res.get_data(as_text=True))

    def test_failed_polls_must_be_consecutive(self):
        self.down["w1.example.com"] = "HTTP 503: down"
        self._cycle()
        self._cycle()
        self.down.clear()
        self._cycle()
        self.down["w1.example.com"] = "HTTP 503: down"
        self._cycle()
        self._cycle()
        self.assertEqual(self._health()["workers_offline"], [])

    def test_first_success_clears_the_flag(self):
        self.down["w1.example.com"] = "HTTP 503: down"
        for _ in range(4):
            self._cycle()
        self.assertEqual(self._health()["status"], "degraded")
        self.down.clear()
        self._cycle()
        data = self._health()
        self.assertEqual(data["workers_offline"], [])
        self.assertEqual(data["status"], "ok")

    def test_state_changes_are_logged_once_each(self):
        self.down["w1.example.com"] = "HTTP 503: down"
        with self.assertLogs("llm-router.router", level="INFO") as logs:
            for _ in range(5):
                self._cycle()
            self.down.clear()
            self._cycle()
            self._cycle()
        self.assertEqual(len(logs.output), 2)
        self.assertIn("w1.example.com is offline", logs.output[0])
        self.assertIn("HTTP 503: down", logs.output[0])
        self.assertIn("w1.example.com is back online", logs.output[1])

    def test_exception_in_a_cycle_does_not_kill_the_loop(self):
        # The loop waits three times: two more cycles follow the first, then the stop.
        self.poller.stop_event = MagicMock()
        self.poller.stop_event.wait.side_effect = [False, False, True]
        polls = []

        def poll(worker, timeout=4.0):
            polls.append(worker.clean_host)
            if len(polls) <= 2:
                raise RuntimeError("boom")
            return self._poll(worker)

        with patch("router.poll_worker_limits", side_effect=poll), \
                self.assertLogs("llm-router.router", level="ERROR") as logs:
            self.poller.run_forever()
        self.assertEqual(len(polls), 6)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(self._health()["last_poll"], "2027-01-15T08:00:00Z")

    def test_failed_cycle_does_not_move_last_poll(self):
        self._cycle()
        self.now += 60
        with patch("router.poll_worker_limits", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.poller.run_cycle()
        self.assertEqual(self._health()["last_poll"], "2027-01-15T08:01:00Z")

    def test_stale_poller_is_degraded(self):
        from router import POLLER_STALE_SECONDS
        self._cycle()
        self.now += POLLER_STALE_SECONDS
        data = self._health()
        self.assertEqual(data["status"], "ok")
        self.assertNotIn("poller_stale", data)
        self.now += 1
        data = self._health()
        self.assertEqual(data["status"], "degraded")
        self.assertIs(data["poller_stale"], True)

    def test_poller_that_never_completed_a_cycle_is_stale_after_the_limit(self):
        from router import POLLER_STALE_SECONDS
        data = self._health()
        self.assertIsNone(data["last_poll"])
        self.assertEqual(data["status"], "ok")
        self.now += POLLER_STALE_SECONDS + 1
        data = self._health()
        self.assertEqual(data["status"], "degraded")
        self.assertIs(data["poller_stale"], True)

    def test_offline_flag_does_not_change_selection(self):
        self.down["w1.example.com"] = "HTTP 503: down"
        for _ in range(3):
            self._cycle()
        self.down.clear()
        posted = []

        def post(url, **kwargs):
            posted.append(url)
            m = MagicMock()
            m.status_code = 200
            m.content = b'{"status": "SUCCESS"}'
            m.headers = {"Content-Type": "application/json"}
            return m

        auth = {"Authorization": "Basic " + base64.b64encode(b"admin:adminpass").decode("ascii")}
        with patch("router.poll_worker_limits", side_effect=self._poll), patch("requests.post", side_effect=post):
            for _ in range(8):
                self.app.test_client().post("/router/chat", json={"prompt": "test"}, headers=auth)
        self.assertIn("https://w1.example.com/chat", posted)

    def test_main_starts_the_poller_only_on_a_router(self):
        import app as app_module
        for is_router, expected in ((True, 1), (False, 0)):
            cfg = AppConfig(is_worker=not is_router, is_router=is_router, port=8799, user="a", password="b",
                            default_model="Gemini 4 Hydrogen (High)", workers=[self.w1] if is_router else [])
            with patch("app.load_config", return_value=cfg), patch("app.resolve_agy_binary", return_value="/usr/bin/agy"), \
                    patch("app.LimitsTracker"), patch("app.signal.signal"), patch("flask.Flask.run"), \
                    patch("router.WorkerPoller.start") as start:
                app_module.main()
            self.assertEqual(start.call_count, expected)


# ---------------------------------------------------------------------------------------------------------------
# Codex backend and interleave mode
# ---------------------------------------------------------------------------------------------------------------

from codex_executor import CodexConfig, execute_codex_prompt, parse_codex_events  # noqa: E402
from codex_limits import parse_codex_rate_limits, seconds_until_reset  # noqa: E402
from config import InterleaveConfig  # noqa: E402
from router import InterleaveRotation, WorkerLoad, poll_worker_limits, quota_exhaustion  # noqa: E402
from worker import create_codex_blueprint  # noqa: E402

CODEX_SUCCESS_STDOUT = "\n".join([
    '{"type":"thread.started","thread_id":"t-1"}',
    '{"type":"item.completed","item":{"id":"item_0","type":"error","message":"Code Mode is unavailable"}}',
    '{"type":"turn.started"}',
    '{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"{\\"configs\\":[{\\"a\\":1}],\\"notes\\":\\"n\\"}"}}',
    '{"type":"turn.completed","usage":{"input_tokens":21364,"cached_input_tokens":1000,"output_tokens":2818,'
    '"reasoning_output_tokens":2184}}',
])
CODEX_QUOTA_STDOUT = "\n".join([
    '{"type":"thread.started","thread_id":"t-2"}',
    '{"type":"turn.started"}',
    '{"type":"error","message":"You\'ve hit your usage limit. Upgrade to Pro or try again at 3:45 PM."}',
    '{"type":"turn.failed","error":{"message":"You\'ve hit your usage limit. Upgrade to Pro or try again at 3:45 PM."}}',
])
CODEX_AUTH_STDOUT = "\n".join([
    '{"type":"thread.started","thread_id":"t-3"}',
    '{"type":"error","message":"Reconnecting... 5/5 (unexpected status 401 Unauthorized: Missing bearer)"}',
    '{"type":"turn.failed","error":{"message":"unexpected status 401 Unauthorized: Missing bearer or basic '
    'authentication in header, url: https://api.openai.com/v1/responses"}}',
])
CODEX_EMPTY_STDOUT = "\n".join([
    '{"type":"thread.started","thread_id":"t-4"}',
    '{"type":"turn.started"}',
    '{"type":"turn.completed","usage":{"input_tokens":5000,"cached_input_tokens":0,"output_tokens":0,'
    '"reasoning_output_tokens":0}}',
])
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["configs", "notes"],
          "properties": {"configs": {"type": "array", "items": {"type": "object"}}, "notes": {"type": "string"}}}


def _codex_cfg(**kw):
    values = dict(binary="/usr/bin/codex", model="gpt-6-luna", reasoning_effort="high", timeout=600)
    values.update(kw)
    return CodexConfig(**values)


def _proc(stdout, returncode=0, stderr="Reading additional input from stdin...\n"):
    return MagicMock(stdout=stdout, stderr=stderr, returncode=returncode)


class TestCodexExecutor(unittest.TestCase):
    """`codex exec --json` output parsed into the agy worker's answer shape; failures mapped to agy's HTTP codes."""

    def test_success_with_schema_has_agy_shape(self):
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_SUCCESS_STDOUT)) as run:
            res = execute_codex_prompt(_codex_cfg(), "the prompt", 600, json_schema=SCHEMA)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["structured_output"], {"configs": [{"a": 1}], "notes": "n"})
        self.assertEqual(res["model"], "gpt-6-luna")
        self.assertEqual(res["conversation_id"], "t-1")
        self.assertEqual(res["usage"], {"input_tokens": 21364, "output_tokens": 2818, "total_tokens": 24182,
                                        "thinking_tokens": 2184, "cache_read_tokens": 1000})
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["/usr/bin/codex", "exec"])
        for flag in ("--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--output-schema"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("-s") + 1], "read-only")
        self.assertEqual(cmd[cmd.index("-m") + 1], "gpt-6-luna")
        self.assertIn('model_reasoning_effort="high"', cmd)
        self.assertIn("shell_tool", cmd)
        self.assertEqual(cmd[-1], "-")
        self.assertEqual(run.call_args.kwargs["input"], "the prompt")
        self.assertEqual(run.call_args.kwargs["timeout"], 600)

    def test_schema_file_is_removed_after_the_run(self):
        seen = {}

        def fake_run(cmd, **kw):
            path = cmd[cmd.index("--output-schema") + 1]
            with open(path) as f:
                seen["schema"] = json.load(f)
            seen["path"] = path
            return _proc(CODEX_SUCCESS_STDOUT)

        import os
        with patch("codex_executor.subprocess.run", side_effect=fake_run):
            execute_codex_prompt(_codex_cfg(), "p", 600, json_schema=SCHEMA)
        self.assertEqual(seen["schema"], SCHEMA)
        self.assertFalse(os.path.exists(seen["path"]))

    def test_usage_limit_is_429(self):
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_QUOTA_STDOUT, returncode=1)):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_codex_prompt(_codex_cfg(), "p", 600, json_schema=SCHEMA)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("usage limit", ctx.exception.message)

    def test_auth_error_is_502(self):
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_AUTH_STDOUT, returncode=1)):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_codex_prompt(_codex_cfg(), "p", 600, json_schema=SCHEMA)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("auth error", ctx.exception.message)
        self.assertIn("401 Unauthorized", ctx.exception.details["error"])
        self.assertNotIn("stderr", ctx.exception.details)

    def test_empty_output_is_success_without_structured_output(self):
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_EMPTY_STDOUT)):
            res = execute_codex_prompt(_codex_cfg(), "p", 600, json_schema=SCHEMA)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertNotIn("structured_output", res)
        self.assertEqual(res["response"], "")

    def test_non_json_message_is_success_without_structured_output(self):
        out = CODEX_SUCCESS_STDOUT.replace('"text":"{\\"configs', '"text":"sorry {\\"configs')
        with patch("codex_executor.subprocess.run", return_value=_proc(out)):
            res = execute_codex_prompt(_codex_cfg(), "p", 600, json_schema=SCHEMA)
        self.assertNotIn("structured_output", res)

    def test_timeout_is_504(self):
        import subprocess as sp
        with patch("codex_executor.subprocess.run", side_effect=sp.TimeoutExpired(cmd="codex", timeout=5)):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_codex_prompt(_codex_cfg(), "p", 5, json_schema=SCHEMA)
        self.assertEqual(ctx.exception.status_code, 504)

    def test_nonzero_exit_without_turn_failed_is_502(self):
        with patch("codex_executor.subprocess.run", return_value=_proc("", returncode=2, stderr="boom")):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_codex_prompt(_codex_cfg(), "p", 600)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("boom", ctx.exception.message)

    def test_text_request_has_no_output_schema(self):
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_SUCCESS_STDOUT)) as run:
            res = execute_codex_prompt(_codex_cfg(), "p", 600)
        self.assertNotIn("--output-schema", run.call_args.args[0])
        self.assertNotIn("structured_output", res)
        self.assertIn("configs", res["response"])

    def test_parse_events_ignores_noise(self):
        ev = parse_codex_events("banner\n{bad json\n" + CODEX_SUCCESS_STDOUT)
        self.assertEqual(ev["thread_id"], "t-1")
        self.assertIsNone(ev["failed"])


class TestCodexWorkerEndpoints(unittest.TestCase):
    def _client(self, tracker):
        app = Flask(__name__)
        app.register_blueprint(create_codex_blueprint(tracker, _codex_cfg(timeout=300)))
        return app.test_client()

    def _tracker(self, group):
        tracker = MagicMock()
        tracker.get_limits.return_value = {"updated_at": 1, "groups": {"codex": group}}
        tracker.codex_group.return_value = group
        return tracker

    def test_limits_and_chat_ignore_request_model_and_cap_timeout(self):
        client = self._client(self._tracker({"weekly_remaining": 0.3, "five_hour_remaining": 1.0}))
        self.assertEqual(client.get("/codex/limits").get_json()["groups"]["codex"]["weekly_remaining"], 0.3)
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_SUCCESS_STDOUT)) as run:
            res = client.post("/codex/chat", json={"prompt": "p", "model": "Gemini 4 Hydrogen (High)",
                                                   "effort": "low", "timeout": 600, "json_schema": SCHEMA})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["model"], "gpt-6-luna")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-m") + 1], "gpt-6-luna")
        self.assertIn('model_reasoning_effort="high"', cmd)
        self.assertEqual(run.call_args.kwargs["timeout"], 300)

    def test_usage_limit_refusal_carries_reset_the_router_understands(self):
        import time as _time
        reset_ts = int(_time.time()) + 7200
        tracker = self._tracker({"weekly_remaining": 0.3, "five_hour_remaining": 0.0, "five_hour_reset_ts": reset_ts})
        with patch("codex_executor.subprocess.run", return_value=_proc(CODEX_QUOTA_STDOUT, returncode=1)), \
                patch("threading.Thread"):
            res = self._client(tracker).post("/codex/chat", json={"prompt": "p", "json_schema": SCHEMA})
        self.assertEqual(res.status_code, 429)
        self.assertIn("RESOURCE_EXHAUSTED", res.get_json()["error"])
        seconds, named = quota_exhaustion(res.get_data(as_text=True))
        self.assertTrue(named)
        self.assertTrue(7100 <= seconds <= 7200)


class TestCodexQuotaParsing(unittest.TestCase):
    SNAPSHOT = {"ordinaryUsageAllowed": True, "rateLimits": {
        "limitId": "codex",
        "primary": {"usedPercent": 25, "windowDurationMins": 300, "resetsAt": 1796511293},
        "secondary": {"usedPercent": 67, "windowDurationMins": 10080, "resetsAt": 1796908395},
        "rateLimitReachedType": None, "planType": "plus"}}

    def test_snapshot_gives_remaining_and_resets(self):
        g = parse_codex_rate_limits(self.SNAPSHOT)
        self.assertAlmostEqual(g["five_hour_remaining"], 0.75)
        self.assertAlmostEqual(g["weekly_remaining"], 0.33)
        self.assertEqual(g["five_hour_reset"], "2026-12-05T22:54:53Z")
        self.assertEqual(g["weekly_reset_ts"], 1796908395)
        self.assertFalse(g["limit_reached"])

    def test_limit_reached_zeroes_five_hour(self):
        snap = json.loads(json.dumps(self.SNAPSHOT))
        snap["rateLimits"]["rateLimitReachedType"] = "rate_limit_reached"
        self.assertEqual(parse_codex_rate_limits(snap)["five_hour_remaining"], 0.0)
        snap = json.loads(json.dumps(self.SNAPSHOT))
        snap["ordinaryUsageAllowed"] = False
        self.assertEqual(parse_codex_rate_limits(snap)["five_hour_remaining"], 0.0)

    def test_missing_windows_count_as_used(self):
        g = parse_codex_rate_limits({"rateLimits": {}})
        self.assertEqual((g["five_hour_remaining"], g["weekly_remaining"]), (0.0, 0.0))

    def test_seconds_until_reset_takes_the_exhausted_window(self):
        now = 1_796_500_000
        snap = json.loads(json.dumps(self.SNAPSHOT))
        snap["rateLimits"]["secondary"]["usedPercent"] = 100
        g = parse_codex_rate_limits(snap)
        self.assertEqual(seconds_until_reset(g, now=now), 1796908395 - now)
        self.assertIsNone(seconds_until_reset(parse_codex_rate_limits(self.SNAPSHOT), now=now))

    def test_router_polls_codex_endpoint_and_ranks_by_codex_quota(self):
        target = WorkerTarget("local-codex", "u", "p", url="http://127.0.0.1:8799", backend="codex")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"groups": {"codex": {"weekly_remaining": 0.33, "five_hour_remaining": 0.75}}}
        with patch("requests.get", return_value=resp) as get:
            st = poll_worker_limits(target)
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8799/codex/limits")
        self.assertEqual(st.quota("gemini"), (0.33, 0.75))
        self.assertEqual(select_best_workers([st], "gemini")[0][1], 0.75)
        self.assertEqual(st.to_dict()["quotas"]["codex"]["five_hour_remaining"], 0.75)
        st.codex_5h = 0.0
        self.assertEqual(select_best_workers([st], "gemini"), [])


class TestCodexConfig(unittest.TestCase):
    BASE = {"is_worker": True, "is_router": True, "default_model": "Gemini 4 Hydrogen (High)", "port": 8799,
            "user": "selfuser", "password": "selfpass"}
    CODEX = {"enabled": True, "model": "gpt-6-luna", "reasoning_effort": "high", "timeout": 600, "max_inflight": 3}

    def _validate(self, **extra):
        data = dict(self.BASE, **extra)
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                patch("config.resolve_codex_binary", return_value="/usr/bin/codex"):
            return validate_config_data(data)

    def _errors(self, **extra):
        return [m for lvl, m in self._validate(**extra) if lvl == "ERROR"]

    def _load(self, data):
        import os
        import yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(data, f)
            path = f.name
        try:
            with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                    patch("config.resolve_codex_binary", return_value="/usr/bin/codex"):
                return load_config(path)
        finally:
            os.remove(path)

    def test_valid_codex_section(self):
        self.assertEqual(self._errors(codex=self.CODEX), [])

    def test_every_codex_key_but_max_inflight_is_required(self):
        for key in ("model", "reasoning_effort", "timeout"):
            section = {k: v for k, v in self.CODEX.items() if k != key}
            self.assertTrue(any(f"'codex.{key}'" in e for e in self._errors(codex=section)), key)

    def test_invalid_codex_values(self):
        for key, bad in (("reasoning_effort", "extreme"), ("timeout", 0), ("timeout", 99999),
                         ("max_inflight", 0), ("model", "  "), ("enabled", "maybe")):
            self.assertTrue(self._errors(codex=dict(self.CODEX, **{key: bad})), (key, bad))

    def test_codex_needs_worker_mode_and_binary(self):
        data = dict(self.BASE, is_worker=False, workers=[{"host": "w1.example.com", "user": "u", "password": "p"}],
                    codex=self.CODEX)
        with patch("config.resolve_codex_binary", return_value=None):
            errors = [m for lvl, m in validate_config_data(data) if lvl == "ERROR"]
        self.assertTrue(any("is_worker" in e for e in errors))
        self.assertTrue(any("codex CLI was not found" in e for e in errors))

    def test_worker_backend_and_cap_validated(self):
        w = {"host": "w1.example.com", "user": "u", "password": "p"}
        self.assertTrue(self._errors(workers=[dict(w, backend="claude")]))
        self.assertTrue(self._errors(workers=[dict(w, max_inflight=-1)]))
        self.assertEqual(self._errors(workers=[dict(w, backend="codex", max_inflight=2)]), [])

    def test_interleave_validated(self):
        self.assertTrue(self._errors(interleave={"enabled": True, "codex_every": 0}))
        self.assertTrue(self._errors(interleave={"enabled": "x"}))
        self.assertTrue(self._errors(is_router=False, interleave={"enabled": True}))
        warns = [m for lvl, m in self._validate(interleave={"enabled": True}) if lvl == "WARN"]
        self.assertTrue(any("no 'codex' worker" in w for w in warns))
        self.assertEqual(self._errors(codex=self.CODEX, interleave={"enabled": True, "codex_every": 3}), [])

    def test_hybrid_with_codex_offers_local_and_local_codex(self):
        cfg = self._load(dict(self.BASE, codex=self.CODEX, interleave={"enabled": True},
                              workers=[{"host": "w1.example.com", "user": "u", "password": "p"},
                                       {"host": "w1.example.com", "user": "u", "password": "p", "backend": "codex",
                                        "max_inflight": 2}]))
        self.assertEqual([w.name for w in cfg.workers], ["local", "local-codex", "w1.example.com", "codex@w1.example.com"])
        local_codex = cfg.workers[1]
        self.assertEqual(local_codex.chat_url, "http://127.0.0.1:8799/codex/chat")
        self.assertEqual(local_codex.max_inflight, 3)
        self.assertEqual(cfg.workers[3].limits_url, "https://w1.example.com/codex/limits")
        self.assertEqual(cfg.workers[0].chat_url, "http://127.0.0.1:8799/chat")
        self.assertEqual(cfg.codex.model, "gpt-6-luna")
        self.assertEqual(cfg.interleave.codex_every, 2)

    def test_interleave_absent_or_disabled_is_off(self):
        self.assertIsNone(self._load(dict(self.BASE)).interleave)
        self.assertIsNone(self._load(dict(self.BASE, interleave={"enabled": False})).interleave)
        self.assertIsNone(self._load(dict(self.BASE)).codex)


class _InterleaveHarness:
    """Five agy workers G1..G5 and the local Codex C behind a router in interleave mode."""

    AUTH = {"Authorization": "Basic " + base64.b64encode(b"admin:adminpass").decode("ascii")}

    def setUp(self):
        self.g = [WorkerTarget(f"g{i}.example.com", "u", "p") for i in range(1, 6)]
        self.c = WorkerTarget("local-codex", "u", "p", url="http://127.0.0.1:8799", backend="codex")
        self.label = {w.name: f"G{i}" for i, w in enumerate(self.g, 1)}
        self.label.update({"local-codex": "C", "openai-fallback": "F"})
        self.by_url = {w.chat_url: w.name for w in self.g + [self.c]}
        self.quota = {w.name: 0.9 for w in self.g + [self.c]}
        self.offline = set()
        self.refusing = {}  # worker name -> (HTTP status, body)
        self.posted = []
        self.now = 1_800_000_000.0

    def _app(self, every=2, fallback=True, workers=None, interleave=True):
        from app import create_app
        cfg = AppConfig(
            is_worker=False, is_router=True, port=8799, user="admin", password="adminpass",
            default_model="Gemini 4 Hydrogen (High)", workers=workers or self.g + [self.c],
            fallback=FallbackConfig(api_key="sk-test") if fallback else None,
            interleave=InterleaveConfig(codex_every=every) if interleave else None,
        )
        app = create_app(cfg)
        app.blueprints["router"].refusal_cooldown.clock = lambda: self.now
        return app

    def _status(self, w, timeout=4.0):
        if w.name in self.offline:
            return WorkerStatus(target=w, is_online=False, error="down")
        q = self.quota[w.name]
        if w.backend == "codex":
            return WorkerStatus(target=w, is_online=True, status_code=200, codex_weekly=1.0, codex_5h=q)
        return WorkerStatus(target=w, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=q)

    def _post(self, url, **kwargs):
        name = self.by_url[url]
        self.posted.append(self.label[name])
        m = MagicMock()
        if name in self.refusing:
            m.status_code, m.text = self.refusing[name]
        else:
            m.status_code = 200
            m.content = b'{"status": "SUCCESS", "response": "ok"}'
            m.headers = {"Content-Type": "application/json"}
        return m

    def _calls(self, app, n):
        out = []
        with patch("router.poll_worker_limits", side_effect=self._status), \
                patch("requests.post", side_effect=self._post), \
                patch("router.call_openai_fallback",
                      return_value={"status": "SUCCESS", "response": "fb", "source": "openai-fallback"}):
            for _ in range(n):
                res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
                out.append(self.label[res.headers.get("X-Routed-Worker")])
        return out


class TestInterleaveOrder(_InterleaveHarness, unittest.TestCase):
    def test_strict_alternation_round_robin(self):
        self.assertEqual(self._calls(self._app(), 12),
                         ["G1", "C", "G2", "C", "G3", "C", "G4", "C", "G5", "C", "G1", "C"])

    def test_codex_every_three(self):
        self.assertEqual(self._calls(self._app(every=3), 9), ["G1", "G2", "C", "G3", "G4", "C", "G5", "G1", "C"])

    def test_codex_answer_headers(self):
        app = self._app()
        with patch("router.poll_worker_limits", side_effect=self._status), \
                patch("requests.post", side_effect=self._post):
            app.test_client().post("/router/chat", json={"prompt": "x"}, headers=self.AUTH)
            res = app.test_client().post("/router/chat", json={"prompt": "x"}, headers=self.AUTH)
        self.assertEqual(res.headers["X-Routed-Worker"], "local-codex")
        self.assertEqual(res.headers["X-Routed-Model-Group"], "codex")

    def test_dead_gemini_node_drops_out_without_a_gap(self):
        """Case 1: G2 exhausted, in cooldown or offline: never called, the rotation closes up."""
        for make_dead in (lambda: self.quota.__setitem__("g2.example.com", 0.0),
                          lambda: self.offline.add("g2.example.com")):
            self.setUp()
            make_dead()
            self.assertEqual(self._calls(self._app(), 10), ["G1", "C", "G3", "C", "G4", "C", "G5", "C", "G1", "C"])
            self.assertNotIn("G2", self.posted)
        self.setUp()
        app = self._app()
        app.blueprints["router"].refusal_cooldown.record("g2.example.com", "HTTP 502: blocked")
        self.assertEqual(self._calls(app, 4), ["G1", "C", "G3", "C"])
        self.assertNotIn("G2", self.posted)

    def test_node_back_rejoins_at_natural_position_without_burst(self):
        """Case 2: G2 back after an outage gets its turn after G1 and then once per cycle."""
        app = self._app()
        self.quota["g2.example.com"] = 0.0
        self.assertEqual(self._calls(app, 4), ["G1", "C", "G3", "C"])
        self.quota["g2.example.com"] = 0.9
        later = self._calls(app, 20)
        self.assertEqual(later[:8], ["G4", "C", "G5", "C", "G1", "C", "G2", "C"])
        self.assertEqual(later.count("G2"), 2)

    def test_codex_exhausted_pauses_alternation_and_resumes(self):
        """Case 3: no Codex: all calls round-robin over Gemini; Codex back: alternation resumes by itself."""
        app = self._app()
        self.quota["local-codex"] = 0.0
        self.assertEqual(self._calls(app, 6), ["G1", "G2", "G3", "G4", "G5", "G1"])
        self.quota["local-codex"] = 0.9
        self.assertEqual(self._calls(app, 4), ["G2", "C", "G3", "C"])

    def test_all_gemini_exhausted_goes_to_codex_within_cap(self):
        """Case 4: no Gemini: every call to Codex; Codex at its cap for the whole wait, or exhausted: fallback."""
        for name in self.quota:
            if name != "local-codex":
                self.quota[name] = 0.0
        self.c.max_inflight = 2
        app = self._app()
        self.assertEqual(self._calls(app, 4), ["C", "C", "C", "C"])
        app.blueprints["router"].slot_wait_seconds = 0.05
        app.blueprints["router"].worker_load.inflight["local-codex"] = 2
        self.posted.clear()
        self.assertEqual(self._calls(app, 2), ["F", "F"])
        self.assertEqual(self.posted, [])
        app.blueprints["router"].worker_load.inflight["local-codex"] = 0
        self.quota["local-codex"] = 0.0
        self.assertEqual(self._calls(app, 1), ["F"])

    def test_codex_at_cap_is_waited_for_not_sent_to_fallback(self):
        """No Gemini and Codex at its cap: the call waits for a slot and goes to Codex when one frees."""
        for name in self.quota:
            if name != "local-codex":
                self.quota[name] = 0.0
        self.c.max_inflight = 2
        app = self._app()
        load = app.blueprints["router"].worker_load
        rotation = app.blueprints["router"].interleave_rotation
        load.inflight["local-codex"] = 2
        calls_before = rotation.calls
        threading.Timer(0.2, load.release, args=("local-codex",)).start()
        started = time.monotonic()
        self.assertEqual(self._calls(app, 1), ["C"])
        self.assertGreaterEqual(time.monotonic() - started, 0.15)
        self.assertEqual(self.posted, ["C"])
        # The waiting call took one turn, when the slot freed, and gave its own slot back.
        self.assertEqual(rotation.calls, calls_before + 1)
        self.assertEqual(load.inflight["local-codex"], 1)

    def test_retry_after_refusal_waits_for_codex_slot(self):
        """The turn's worker refuses and the only other worker is Codex at its cap: the retry waits for it."""
        for name in self.quota:
            if name not in ("local-codex", "g1.example.com"):
                self.quota[name] = 0.0
        self.refusing["g1.example.com"] = (502, "boom")
        self.c.max_inflight = 1
        app = self._app()
        load = app.blueprints["router"].worker_load
        load.inflight["local-codex"] = 1
        threading.Timer(0.2, load.release, args=("local-codex",)).start()
        self.assertEqual(self._calls(app, 1), ["C"])
        self.assertEqual(self.posted, ["G1", "C"])

    def test_no_eligible_worker_does_not_wait(self):
        """Nobody has quota: straight to the fallback, the slot wait is for busy workers only."""
        for name in self.quota:
            self.quota[name] = 0.0
        app = self._app()
        started = time.monotonic()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.assertLess(time.monotonic() - started, 5)

    def test_turn_node_at_cap_takes_next_in_group_then_other_group(self):
        """Case 5: G2 at its cap: G3 takes the turn; G2 keeps its place in the next cycle."""
        self.g[1].max_inflight = 1
        app = self._app()
        load = app.blueprints["router"].worker_load
        load.inflight["g2.example.com"] = 1
        self.assertEqual(self._calls(app, 4), ["G1", "C", "G3", "C"])
        load.inflight["g2.example.com"] = 0
        self.assertEqual(self._calls(app, 8), ["G4", "C", "G5", "C", "G1", "C", "G2", "C"])
        # The whole agy group at its cap: its turn goes to Codex, the pointer stays usable.
        for w in self.g:
            w.max_inflight = 1
            load.inflight[w.name] = 1
        self.assertEqual(self._calls(app, 2), ["C", "C"])
        for w in self.g:
            load.inflight[w.name] = 0
        self.assertEqual(self._calls(app, 2), ["G3", "C"])

    def test_refusal_retries_once_on_next_in_order_then_fallback(self):
        """Case 6: the picked node refuses: it is left out as today, the call retries once, then fallback."""
        self.refusing["g1.example.com"] = (502, '{"error": "agy failed", "details": {"stderr": "Eligibility check failed"}}')
        app = self._app()
        self.assertEqual(self._calls(app, 1), ["C"])
        self.assertEqual(self.posted, ["G1", "C"])
        cooling = [c["host"] for c in app.blueprints["router"].refusal_cooldown.active()]
        self.assertEqual(cooling, ["g1.example.com"])
        self.posted.clear()
        self.assertEqual(self._calls(app, 3), ["G2", "C", "G3"])
        # Both attempts refuse: fallback after exactly two worker calls.
        self.refusing["g4.example.com"] = (502, "boom")
        self.refusing["local-codex"] = (502, "boom")
        self.posted.clear()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.assertEqual(self.posted, ["C", "G4"])

    def test_quota_found_by_failed_call_resorts_rotation(self):
        """Case 7: a 429 RESOURCE_EXHAUSTED keeps the node out until its reset; next calls skip it at once."""
        self.refusing["local-codex"] = (429, '{"error": "RESOURCE_EXHAUSTED: codex usage limit reached: You\'ve '
                                             'hit your usage limit. Resets in 7200s."}')
        app = self._app()
        self.assertEqual(self._calls(app, 2), ["G1", "G2"])
        self.assertEqual(self.posted, ["G1", "C", "G2"])
        exhausted = app.blueprints["router"].refusal_cooldown.exhausted()
        self.assertEqual([e["host"] for e in exhausted], ["local-codex"])
        self.assertEqual(self._calls(app, 4), ["G3", "G4", "G5", "G1"])
        self.assertEqual(self.posted.count("C"), 1)
        del self.refusing["local-codex"]
        self.now += 7201
        # The retry took a turn of its own, so the codex turns now fall on the other parity.
        self.assertEqual(self._calls(app, 3), ["C", "G2", "C"])

    def test_restart_starts_from_first_node(self):
        """Case 9: the rotation lives in memory: a new router process starts at G1 again."""
        self.assertEqual(self._calls(self._app(), 3), ["G1", "C", "G2"])
        self.assertEqual(self._calls(self._app(), 3), ["G1", "C", "G2"])

    def test_mode_off_keeps_the_old_selection(self):
        """Interleave off: fewest in flight, then highest 5h quota, as before; no retry after a refusal."""
        self.quota["g3.example.com"] = 0.99
        app = self._app(interleave=False, workers=self.g)
        self.assertEqual(self._calls(app, 3), ["G3", "G3", "G3"])
        self.assertIsNone(app.blueprints["router"].interleave_rotation)
        self.refusing["g3.example.com"] = (502, "boom")
        self.posted.clear()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.assertEqual(self.posted, ["G3"])

    def test_health_shows_codex_node_like_the_others(self):
        self.refusing["local-codex"] = (502, "boom")
        app = self._app()
        self._calls(app, 2)
        health = app.test_client().get("/health").get_json()
        self.assertEqual([c["host"] for c in health["workers_in_cooldown"]], ["local-codex"])
        self.assertEqual(health["workers_total"], 6)


class TestInterleaveConcurrency(unittest.TestCase):
    def test_ten_threads_never_share_a_turn(self):
        """Case 8: 10 threads x 1000 calls: every turn is taken exactly once, so the shares are exact."""
        g = [WorkerTarget(f"g{i}.example.com", "u", "p") for i in range(1, 6)]
        c = WorkerTarget("local-codex", "u", "p", backend="codex")
        ranked = [(WorkerStatus(target=w, is_online=True), 0.9) for w in g + [c]]
        load = WorkerLoad()
        rotation = InterleaveRotation(g + [c], InterleaveConfig(codex_every=2))
        picks = []
        picks_lock = threading.Lock()
        barrier = threading.Barrier(10)

        def worker():
            barrier.wait()
            for _ in range(1000):
                item = load.acquire_interleaved(ranked, rotation)
                name = item[0].target.name
                with picks_lock:
                    picks.append(name)
                load.release(name)

        import sys
        # Switch threads as often as possible, so an unlocked read-modify-write of the turn would show.
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [threading.Thread(target=worker) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sys.setswitchinterval(interval)
        self.assertEqual(rotation.calls, 10000)
        self.assertEqual(picks.count("local-codex"), 5000)
        for w in g:
            self.assertEqual(picks.count(w.name), 1000)
        self.assertTrue(all(v == 0 for v in load.inflight.values()))

    def test_more_callers_than_the_cap_all_get_a_slot(self):
        """8 threads against a Codex capped at 3 and no agy worker: nobody is turned away, the cap holds."""
        c = WorkerTarget("local-codex", "u", "p", backend="codex", max_inflight=3)
        ranked = [(WorkerStatus(target=c, is_online=True), 0.9)]
        load = WorkerLoad()
        rotation = InterleaveRotation([c], InterleaveConfig(codex_every=2))
        seen = {"now": 0, "max": 0, "turned_away": 0, "served": 0}
        seen_lock = threading.Lock()

        def worker():
            for _ in range(50):
                item = load.acquire_interleaved(ranked, rotation, wait_until=time.monotonic() + 30)
                with seen_lock:
                    if item is None:
                        seen["turned_away"] += 1
                        continue
                    seen["now"] += 1
                    seen["max"] = max(seen["max"], seen["now"])
                time.sleep(0.001)
                with seen_lock:
                    seen["now"] -= 1
                    seen["served"] += 1
                load.release("local-codex")

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen["turned_away"], 0)
        self.assertEqual(seen["served"], 400)
        self.assertEqual(seen["max"], 3)
        self.assertEqual(rotation.calls, 400)
        self.assertEqual(load.inflight["local-codex"], 0)


if __name__ == "__main__":
    unittest.main()
