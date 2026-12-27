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
            "workers": [{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}]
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
    enabled: true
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
agy:
  enabled: true
is_router: true
workers:
  - host: w1.example.com
    user: u
    password: p
    enabled: true
""")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local", "w1.example.com"])
        local = cfg.workers[0]
        self.assertEqual(local.base_url, "http://127.0.0.1:8799")
        self.assertEqual((local.user, local.password), ("selfuser", "selfpass"))
        self.assertEqual(cfg.workers[1].base_url, "https://w1.example.com")

    def test_hybrid_without_workers_routes_to_local_only(self):
        cfg = self._load("is_worker: true\nis_router: true\nagy:\n  enabled: true\n")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local"])

    def test_router_only_has_no_local_target(self):
        cfg = self._load("""
is_worker: false
is_router: true
workers:
  - host: w1.example.com
    user: u
    password: p
    enabled: true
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
agy:
  enabled: true
is_router: true
workers:
  - host: 127.0.0.1
    user: u
    password: p
    enabled: true
  - host: http://localhost:8799/
    user: u
    password: p
    enabled: true
  - host: 127.0.0.1:9000
    user: u
    password: p
    enabled: true
""")
        self.assertEqual([w.clean_host for w in cfg.workers], ["local", "127.0.0.1:9000"])
        data = {"is_worker": True, "is_router": True, "default_model": "m", "port": 8799, "agy": {"enabled": True},
                "user": "u", "password": "p",
                "workers": [{"host": "127.0.0.1", "user": "u", "password": "p", "enabled": True}]}
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            warns = [msg for lvl, msg in validate_config_data(data) if lvl == "WARN"]
        self.assertTrue(any("this node itself" in w for w in warns))

    def test_router_proxies_to_local_target_with_own_credentials(self):
        cfg = self._load("is_worker: true\nis_router: true\nagy:\n  enabled: true\n")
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
            "workers": [{"host": "w.example.com", "user": "u", "password": "p", "enabled": True}],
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
            "is_worker": True, "is_router": False, "port": 8741, "agy": {"enabled": True},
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
            "is_worker": True, "is_router": False, "port": 8741, "agy": {"enabled": True},
            "user": "u", "password": "p"
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertEqual(errors, [])
        ok_msgs = " ".join(msg for lvl, msg in results if lvl == "OK")
        self.assertIn("No fallback section", ok_msgs)

    def test_fallback_config_enabled_no_key(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741, "agy": {"enabled": True},
            "user": "u", "password": "p",
            "fallback": {"enabled": True, "api_key": ""}
        }
        results = validate_config_data(data)
        errors = [msg for lvl, msg in results if lvl == "ERROR"]
        self.assertTrue(any("api_key" in err for err in errors))

    def test_fallback_config_placeholder_key(self):
        data = {
            "is_worker": True, "is_router": False, "port": 8741, "agy": {"enabled": True},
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

    def test_fallback_timeout_up_to_900_is_accepted(self):
        def errors(timeout):
            data = {
                "is_worker": False, "is_router": True, "port": 8741,
                "user": "u", "password": "p",
                "default_model": "Gemini 4 Hydrogen (High)",
                "workers": [{"host": "w.example.com", "user": "u", "password": "p", "enabled": True}],
                "fallback": {"enabled": True, "api_key": "sk-real-1234", "timeout": timeout}
            }
            return [msg for lvl, msg in validate_config_data(data) if lvl == "ERROR"]
        self.assertEqual(errors(900), [])
        self.assertTrue(any("fallback.timeout" in e for e in errors(901)))

    def test_fallback_config_reasoning_effort_valid(self):
        for eff in ("low", "medium", "high"):
            data = {
                "is_worker": False, "is_router": True, "port": 8741,
                "user": "u", "password": "p",
                "default_model": "Gemini 4 Hydrogen (High)",
                "workers": [{"host": "w.example.com", "user": "u", "password": "p", "enabled": True}],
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
            "workers": [{"host": "w.example.com", "user": "u", "password": "p", "enabled": True}],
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

    def test_openai_fallback_logs_usage_and_cost(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "c1", "model": "gpt-6-luna-2026-11-01", "service_tier": "flex",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 10000, "completion_tokens": 2000, "total_tokens": 12000,
                      "prompt_tokens_details": {"cached_tokens": 8000},
                      "completion_tokens_details": {"reasoning_tokens": 1500}},
        }
        with patch("fallback.requests.post", return_value=mock_resp) as post:
            with self.assertLogs("llm-router.fallback", level="INFO") as logs:
                call_openai_fallback("Say hello", self._make_config(), prompt_cache_key="leaf-x")
        self.assertEqual(post.call_args.kwargs["json"]["prompt_cache_key"], "leaf-x")
        line = [m for m in logs.output if "Fallback API usage" in m][0]
        # 2000*0.05 + 8000*0.005 + 2000*0.25 per 1M = 0.00064
        for part in ("service_tier=flex", "prompt_tokens=10000", "cached_tokens=8000", "completion_tokens=2000",
                     "reasoning_tokens=1500", "cost_usd=0.000640"):
            self.assertIn(part, line)

    def test_call_cost_default_tier_and_unknown_model(self):
        from fallback import call_cost_usd
        usage = normalize_usage({"prompt_tokens": 1_000_000, "completion_tokens": 0,
                                 "prompt_tokens_details": {"cached_tokens": 1_000_000}})
        self.assertAlmostEqual(call_cost_usd("gpt-6-luna", None, usage), 0.01)
        self.assertAlmostEqual(call_cost_usd("gpt-6-luna", "default", usage), 0.01)
        self.assertIsNone(call_cost_usd("gpt-4o-mini", "default", usage))

    def test_openai_fallback_omits_prompt_cache_key_when_absent(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "c", "choices": [{"message": {"content": "x"}}], "usage": {}}
        with patch("fallback.requests.post", return_value=mock_resp) as post:
            call_openai_fallback("hi", self._make_config())
        self.assertNotIn("prompt_cache_key", post.call_args.kwargs["json"])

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

    @staticmethod
    def _flex_busy(headers=None):
        r = MagicMock()
        r.status_code = 429
        body = {"error": {"code": "flex_unavailable", "message": "Flex is busy"}}
        r.json.return_value = body
        r.text = json.dumps(body)
        r.headers = headers or {}
        return r

    def _run(self, answers):
        sent = []
        def post(url, headers, json, timeout):
            sent.append(json.get("service_tier"))
            return answers[len(sent) - 1]
        with patch("fallback.requests.post", side_effect=post):
            try:
                result = call_openai_fallback("t", FallbackConfig(api_key="sk-test", service_tier="flex"))
            except FallbackError as e:
                result = e
        return sent, result

    def test_flex_unavailable_goes_to_standard_at_once(self):
        ok = self._resp(200, {"choices": [{"message": {"content": "ok"}}], "service_tier": "default"})
        sent, result = self._run([self._flex_busy(), ok])
        self.assertEqual(sent, ["flex", None])
        self.assertEqual(result["service_tier"], "default")

    def test_no_credits_fails_fast_without_standard_retry(self):
        broke = self._resp(429, {"error": {"code": "insufficient_quota", "message": "You exceeded your quota"}})
        sent, err = self._run([broke])
        self.assertEqual(sent, ["flex"])
        self.assertTrue(err.no_credits)

    def test_no_credits_text_fails_fast_without_standard_retry(self):
        broke = self._resp(429, {"error": {"message": "No credits remaining on this account"}})
        sent, err = self._run([broke])
        self.assertEqual(sent, ["flex"])
        self.assertTrue(err.no_credits)

    def test_no_credits_alert_is_sent_once(self):
        from alerts import RouterAlerts
        got = []
        a = RouterAlerts(send=got.append, router_host="r")
        self.assertTrue(a.fallback_no_credits("gpt-6-luna", "HTTP 429: insufficient_quota"))
        self.assertFalse(a.fallback_no_credits("gpt-6-luna", "HTTP 429: insufficient_quota"))
        self.assertEqual(len(got), 1)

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

    def _exhausted_fallback_post(self, body):
        w1 = WorkerTarget("w1.example.com", "u", "p")
        app = self._make_app_with_fallback([w1], self._make_fb_config())
        s1 = WorkerStatus(target=w1, is_online=True, status_code=200, gemini_weekly=0.0, gemini_5h=0.5)
        fb_result = {"status": "SUCCESS", "response": "From fallback", "source": "openai-fallback"}
        with patch("router.poll_worker_limits", return_value=s1), \
                patch("router.call_openai_fallback", return_value=fb_result) as fallback:
            res = app.test_client().post("/router/chat", json=body)
        return res, fallback

    def test_prompt_cache_key_reaches_the_fallback_call(self):
        res, fallback = self._exhausted_fallback_post({"prompt": "test", "prompt_cache_key": "leaf-0123456789abcdef"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(fallback.call_args.kwargs["prompt_cache_key"], "leaf-0123456789abcdef")

    def test_bad_prompt_cache_key_is_refused_with_400(self):
        for bad in ("", "   ", 7, ["leaf-x"]):
            with self.subTest(prompt_cache_key=bad):
                res, fallback = self._exhausted_fallback_post({"prompt": "test", "prompt_cache_key": bad})
                self.assertEqual(res.status_code, 400)
                self.assertIn("prompt_cache_key", res.get_json()["error"])
                fallback.assert_not_called()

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
                         {"status": "ok", "is_worker": True, "is_router": False, "components": []})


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
            "workers": [{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}]}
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
            "status": "ok", "is_worker": False, "is_router": True, "components": [],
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
            with patch("app.ConfigReloader", return_value=MagicMock(config=cfg, rejected=False, restart_pending=[])), \
                    patch("app.resolve_agy_binary", return_value="/usr/bin/agy"), \
                    patch("app.LimitsTracker"), patch("app.signal.signal"), patch("flask.Flask.run"), \
                    patch("router.WorkerPoller.start") as start:
                app_module.main()
            self.assertEqual(start.call_count, expected)


# ---------------------------------------------------------------------------------------------------------------
# Codex backend
# ---------------------------------------------------------------------------------------------------------------

from codex_executor import CodexConfig, execute_codex_prompt, parse_codex_events  # noqa: E402
from codex_limits import parse_codex_rate_limits, seconds_until_reset  # noqa: E402
from router import WorkerLoad, poll_worker_limits, quota_exhaustion  # noqa: E402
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
            "user": "selfuser", "password": "selfpass", "agy": {"enabled": True}}
    CODEX = {"enabled": True, "model": "gpt-6-luna", "reasoning_effort": "high", "timeout": 600}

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

    def test_every_codex_key_is_required(self):
        for key in ("model", "reasoning_effort", "timeout"):
            section = {k: v for k, v in self.CODEX.items() if k != key}
            self.assertTrue(any(f"'codex.{key}'" in e for e in self._errors(codex=section)), key)

    def test_invalid_codex_values(self):
        for key, bad in (("reasoning_effort", "extreme"), ("timeout", 0), ("timeout", 99999),
                         ("model", "  "), ("enabled", "maybe")):
            self.assertTrue(self._errors(codex=dict(self.CODEX, **{key: bad})), (key, bad))

    def test_codex_needs_worker_mode_and_binary(self):
        data = dict(self.BASE, is_worker=False, workers=[{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}],
                    codex=self.CODEX)
        with patch("config.resolve_codex_binary", return_value=None):
            errors = [m for lvl, m in validate_config_data(data) if lvl == "ERROR"]
        self.assertTrue(any("is_worker" in e for e in errors))
        self.assertTrue(any("codex CLI was not found" in e for e in errors))

    def test_worker_backend_validated(self):
        w = {"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}
        self.assertTrue(self._errors(workers=[dict(w, backend="llama")]))
        self.assertEqual(self._errors(workers=[dict(w, backend="codex")]), [])

    def test_hybrid_with_codex_offers_local_and_local_codex(self):
        cfg = self._load(dict(self.BASE, codex=self.CODEX,
                              workers=[{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True},
                                       {"host": "w1.example.com", "user": "u", "password": "p", "backend": "codex", "enabled": True}]))
        self.assertEqual([w.name for w in cfg.workers], ["local", "local-codex", "w1.example.com", "codex@w1.example.com"])
        local_codex = cfg.workers[1]
        self.assertEqual(local_codex.chat_url, "http://127.0.0.1:8799/codex/chat")
        self.assertEqual(cfg.workers[3].limits_url, "https://w1.example.com/codex/limits")
        self.assertEqual(cfg.workers[0].chat_url, "http://127.0.0.1:8799/chat")
        self.assertEqual(cfg.codex.model, "gpt-6-luna")

    def test_codex_absent_is_off(self):
        self.assertIsNone(self._load(dict(self.BASE)).codex)


# ---------------------------------------------------------------------------------------------------------------
# Claude backend
# ---------------------------------------------------------------------------------------------------------------

import os  # noqa: E402

from claude_executor import (  # noqa: E402
    CLAUDE_WORKSPACE_DIR, ClaudeConfig, build_claude_command, execute_claude_prompt, parse_claude_events,
)
from claude_limits import ClaudeLimitsTracker, parse_claude_rate_limit, usage_limit_reset  # noqa: E402
from router import structured_output_refusal  # noqa: E402
from worker import create_claude_blueprint  # noqa: E402

CLAUDE_NOW = 1_798_000_000
CLAUDE_5H_RESET = CLAUDE_NOW + 3600
CLAUDE_WEEK_RESET = CLAUDE_NOW + 100_000
CLAUDE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"],
                 "properties": {"answer": {"type": "string"}}}


def _rate_limit_info(five_hour=0.11, seven_day=0.88, five_hour_status="allowed", seven_day_status="allowed_warning",
                     five_hour_reset=CLAUDE_5H_RESET, seven_day_reset=CLAUDE_WEEK_RESET):
    return {
        "status": seven_day_status, "resetsAt": seven_day_reset, "rateLimitType": "seven_day",
        "utilization": seven_day, "overageStatus": "rejected", "isUsingOverage": False,
        "unifiedWindows": {
            "five_hour": {"utilization": five_hour, "resetsAt": five_hour_reset, "status": five_hour_status},
            "seven_day": {"utilization": seven_day, "resetsAt": seven_day_reset, "status": seven_day_status},
        },
    }


def _claude_stdout(event=None, rate_limits=None, **result_fields):
    """A stream-json run: init, the rate-limit events, an assistant line, the result event (`event` replaces it,
    an empty one leaves it out; `result_fields` change fields of the default one)."""
    result = event
    if result is None:
        result = {
            "type": "result", "subtype": "success", "is_error": False, "result": "{\"answer\":\"pong\"}",
            "structured_output": {"answer": "pong"}, "session_id": "s-1", "total_cost_usd": 0.0146,
            "duration_ms": 89251, "num_turns": 2, "api_error_status": None,
            "usage": {"input_tokens": 2, "cache_creation_input_tokens": 22311, "cache_read_input_tokens": 100,
                      "output_tokens": 20350, "output_tokens_details": {"thinking_tokens": 19400}},
            "modelUsage": {"claude-haiku-5-5": {"inputTokens": 2, "outputTokens": 20350}},
        }
        result.update(result_fields)
    lines = [{"type": "system", "subtype": "init", "session_id": "s-1"}]
    for info in ([_rate_limit_info()] if rate_limits is None else rate_limits):
        lines.append({"type": "rate_limit_event", "rate_limit_info": info})
    lines.append({"type": "assistant", "message": {"content": []}})
    if result:
        lines.append(result)
    return "banner\n{bad json\n" + "\n".join(json.dumps(line) for line in lines)


def _claude_cfg(**kw):
    values = dict(binary="/usr/bin/claude", model="claude-haiku-5-5", effort="medium", timeout=600)
    values.update(kw)
    return ClaudeConfig(**values)


class TestClaudeExecutor(unittest.TestCase):
    """`claude -p --output-format stream-json` output parsed into the Codex worker's answer shape."""

    def test_success_with_schema_has_codex_shape(self):
        seen = []
        with patch("claude_executor.subprocess.run", return_value=_proc(_claude_stdout(), stderr="")) as run, \
                patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-not-for-the-cli"}):
            res = execute_claude_prompt(_claude_cfg(), "the prompt", 600, json_schema=CLAUDE_SCHEMA,
                                        on_rate_limit=seen.append)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["response"], "{\"answer\":\"pong\"}")
        self.assertEqual(res["structured_output"], {"answer": "pong"})
        self.assertEqual(res["model"], "claude-haiku-5-5")
        self.assertEqual(res["conversation_id"], "s-1")
        self.assertEqual(res["usage"], {"input_tokens": 22413, "output_tokens": 20350, "total_tokens": 42763,
                                        "thinking_tokens": 19400, "cache_read_tokens": 100})
        self.assertEqual(set(res), {"status", "response", "structured_output", "conversation_id",
                                    "duration_seconds", "model", "usage"})
        self.assertEqual(seen, [_rate_limit_info()])
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["/usr/bin/claude", "-p"])
        self.assertEqual(cmd[cmd.index("--model") + 1], "claude-haiku-5-5")
        self.assertEqual(cmd[cmd.index("--effort") + 1], "medium")
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "stream-json")
        self.assertEqual(json.loads(cmd[cmd.index("--json-schema") + 1]), CLAUDE_SCHEMA)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "")
        for flag in ("--verbose", "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands",
                     "--system-prompt"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--bare", cmd)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["input"], "the prompt")
        self.assertEqual(kwargs["timeout"], 600)
        self.assertEqual(kwargs["cwd"], CLAUDE_WORKSPACE_DIR)
        self.assertNotIn("ANTHROPIC_API_KEY", kwargs["env"])
        self.assertEqual(kwargs["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"], "1")
        self.assertEqual(kwargs["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertEqual(kwargs["env"]["PATH"], os.environ["PATH"])

    def test_text_request_has_no_json_schema_flag(self):
        out = _claude_stdout(result="plain answer", structured_output=None)
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")) as run:
            res = execute_claude_prompt(_claude_cfg(), "p", 600)
        self.assertNotIn("--json-schema", run.call_args.args[0])
        self.assertNotIn("structured_output", res)
        self.assertEqual(res["response"], "plain answer")

    def test_command_passes_model_and_effort_as_configured(self):
        cmd = build_claude_command(_claude_cfg(model="haiku", effort="low"), None)
        self.assertEqual((cmd[cmd.index("--model") + 1], cmd[cmd.index("--effort") + 1]), ("haiku", "low"))

    def test_structured_output_falls_back_to_the_result_text(self):
        out = _claude_stdout(structured_output=None)
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")):
            res = execute_claude_prompt(_claude_cfg(), "p", 600, json_schema=CLAUDE_SCHEMA)
        self.assertEqual(res["structured_output"], {"answer": "pong"})

    def test_non_json_answer_is_success_without_structured_output(self):
        out = _claude_stdout(result="sorry, no", structured_output=None)
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")):
            res = execute_claude_prompt(_claude_cfg(), "p", 600, json_schema=CLAUDE_SCHEMA)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertNotIn("structured_output", res)

    def test_schema_retries_exhausted_is_success_without_structured_output(self):
        result = {"type": "result", "subtype": "error_max_structured_output_retries", "is_error": True,
                  "session_id": "s-2", "usage": {"input_tokens": 5, "output_tokens": 7}}
        with patch("claude_executor.subprocess.run", return_value=_proc(_claude_stdout(event=result), returncode=1,
                                                                        stderr="")):
            res = execute_claude_prompt(_claude_cfg(), "p", 600, json_schema=CLAUDE_SCHEMA)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertNotIn("structured_output", res)
        self.assertEqual(res["model"], "claude-haiku-5-5")

    def test_model_is_the_model_usage_key_with_most_output(self):
        out = _claude_stdout(modelUsage={"claude-haiku-5-5": {"outputTokens": 3},
                                         "claude-fable-5-2": {"outputTokens": 900}})
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")):
            self.assertEqual(execute_claude_prompt(_claude_cfg(), "p", 600)["model"], "claude-fable-5-2")
        out = _claude_stdout(modelUsage={})
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")):
            self.assertEqual(execute_claude_prompt(_claude_cfg(), "p", 600)["model"], "claude-haiku-5-5")

    def test_is_error_is_502_with_the_result_text(self):
        out = _claude_stdout(is_error=True, result="Invalid API key · Please run /login", structured_output=None)
        seen = []
        with patch("claude_executor.subprocess.run", return_value=_proc(out, returncode=1, stderr="noise")):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), "p", 600, json_schema=CLAUDE_SCHEMA, on_rate_limit=seen.append)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("Please run /login", ctx.exception.message)
        self.assertIn("Please run /login", ctx.exception.details["error"])
        self.assertNotIn("stderr", ctx.exception.details)
        self.assertEqual(len(seen), 1)

    def test_nonzero_exit_with_a_success_result_is_502(self):
        with patch("claude_executor.subprocess.run", return_value=_proc(_claude_stdout(), returncode=3,
                                                                        stderr="boom")):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), "p", 600)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("boom", ctx.exception.message)

    def test_no_result_event_is_502(self):
        for stdout, stderr, expected in ((_claude_stdout(event={}), "", "no result event (exit code 0)"),
                                         ("not json at all", "crashed", "crashed")):
            with patch("claude_executor.subprocess.run", return_value=_proc(stdout, stderr=stderr)):
                with self.assertRaises(AgyExecutionError) as ctx:
                    execute_claude_prompt(_claude_cfg(), "p", 600)
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertIn(expected, ctx.exception.message)

    def test_rejected_window_is_429_with_its_reset(self):
        info = _rate_limit_info(seven_day=1.0, seven_day_status="rejected")
        out = _claude_stdout(is_error=True, result="You've hit your limit", structured_output=None,
                             rate_limits=[_rate_limit_info(), info])
        with patch("claude_executor.subprocess.run", return_value=_proc(out, returncode=1, stderr="")):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), "p", 600)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("usage limit reached", ctx.exception.message)
        self.assertEqual(ctx.exception.details["resets_at"], CLAUDE_WEEK_RESET)

    def test_failed_run_at_full_utilization_is_429(self):
        info = _rate_limit_info(five_hour=1.0, five_hour_status="allowed_warning")
        out = _claude_stdout(is_error=True, result="limit", structured_output=None, rate_limits=[info])
        with patch("claude_executor.subprocess.run", return_value=_proc(out, returncode=1, stderr="")):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), "p", 600)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.details["resets_at"], CLAUDE_5H_RESET)

    def test_successful_run_at_full_utilization_is_an_answer(self):
        info = _rate_limit_info(five_hour=1.0, five_hour_status="allowed_warning")
        with patch("claude_executor.subprocess.run", return_value=_proc(_claude_stdout(rate_limits=[info]),
                                                                        stderr="")):
            self.assertEqual(execute_claude_prompt(_claude_cfg(), "p", 600)["status"], "SUCCESS")

    def test_timeout_is_504_and_still_reports_the_rate_limit(self):
        import subprocess as sp
        partial = _claude_stdout(event={}).encode("utf-8")
        seen = []
        with patch("claude_executor.subprocess.run",
                   side_effect=sp.TimeoutExpired(cmd="claude", timeout=5, output=partial)):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), "p", 5, on_rate_limit=seen.append)
        self.assertEqual(ctx.exception.status_code, 504)
        self.assertEqual(seen, [_rate_limit_info()])

    def test_parse_events_keeps_the_last_rate_limit(self):
        first, last = _rate_limit_info(five_hour=0.10), _rate_limit_info(five_hour=0.12)
        events = parse_claude_events(_claude_stdout(rate_limits=[first, last]))
        self.assertEqual(events["rate_limit"], last)
        self.assertEqual(events["result"]["subtype"], "success")
        self.assertEqual(parse_claude_events("banner\n{bad"), {"result": None, "rate_limit": None})

    def test_bad_prompt_and_schema_are_400(self):
        for prompt, schema in (("  ", None), ("p", {"type": "array"})):
            with self.assertRaises(AgyExecutionError) as ctx:
                execute_claude_prompt(_claude_cfg(), prompt, 600, json_schema=schema)
            self.assertEqual(ctx.exception.status_code, 400)


class TestClaudeLimits(unittest.TestCase):
    """The tracker: plain remaining quota from the last rate-limit event of a run, no polling."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="llm-router-test-claude-")
        self.path = os.path.join(self.dir, "claude_limits.json")
        self.now = float(CLAUDE_NOW)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _tracker(self):
        return ClaudeLimitsTracker(storage_path=self.path, clock=lambda: self.now)

    def test_unknown_state_has_full_remaining(self):
        payload = self._tracker().get_limits()
        group = payload["groups"]["claude"]
        self.assertFalse(group["known"])
        self.assertFalse(group["limit_reached"])
        self.assertEqual((group["weekly_remaining"], group["five_hour_remaining"]), (1.0, 1.0))
        self.assertEqual((group["weekly_utilization"], group["five_hour_utilization"]), (0.0, 0.0))
        self.assertIsNone(group["weekly_reset_ts"])
        self.assertIsNone(payload["updated_at"])
        self.assertFalse(os.path.exists(self.path))

    def test_remaining_is_one_minus_utilization(self):
        tracker = self._tracker()
        tracker.record(_rate_limit_info(five_hour=0.11, seven_day=0.88))
        payload = tracker.get_limits()
        group = payload["groups"]["claude"]
        self.assertEqual(group["name"], "Claude")
        self.assertTrue(group["known"])
        self.assertAlmostEqual(group["weekly_remaining"], 0.12)
        self.assertAlmostEqual(group["five_hour_remaining"], 0.89)
        self.assertEqual((group["weekly_utilization"], group["five_hour_utilization"]), (0.88, 0.11))
        self.assertEqual((group["weekly_reset_ts"], group["five_hour_reset_ts"]), (CLAUDE_WEEK_RESET, CLAUDE_5H_RESET))
        self.assertEqual(group["five_hour_reset"], "2026-12-23T05:26:40Z")
        self.assertFalse(group["limit_reached"])
        self.assertEqual(payload["updated_at"], CLAUDE_NOW)
        self.assertEqual(payload["updated_at_iso"], "2026-12-23T04:26:40Z")

    def test_utilization_above_one_has_zero_remaining(self):
        tracker = self._tracker()
        tracker.record(_rate_limit_info(five_hour=1.07))
        self.assertEqual(tracker.claude_group()["five_hour_remaining"], 0.0)

    def test_window_whose_reset_is_in_the_past_counts_as_unused(self):
        tracker = self._tracker()
        tracker.record(_rate_limit_info(five_hour=0.95, seven_day=0.88))
        self.now = CLAUDE_5H_RESET + 1
        group = tracker.claude_group()
        self.assertEqual((group["five_hour_utilization"], group["five_hour_remaining"]), (0.0, 1.0))
        self.assertIsNone(group["five_hour_reset_ts"])
        self.assertAlmostEqual(group["weekly_remaining"], 0.12)
        self.assertTrue(group["known"])

    def test_rejected_window_is_limit_reached_until_its_reset(self):
        tracker = self._tracker()
        tracker.record(_rate_limit_info(five_hour=0.3, seven_day=0.97, seven_day_status="rejected"))
        group = tracker.claude_group()
        self.assertTrue(group["limit_reached"])
        self.assertEqual(group["weekly_remaining"], 0.0)
        self.assertAlmostEqual(group["five_hour_remaining"], 0.7)
        self.now = CLAUDE_WEEK_RESET + 1
        group = tracker.claude_group()
        self.assertFalse(group["limit_reached"])
        self.assertEqual(group["weekly_remaining"], 1.0)

    def test_persistence_round_trip(self):
        self._tracker().record(_rate_limit_info(five_hour=0.4, seven_day=0.6))
        with open(self.path, encoding="utf-8") as f:
            stored = json.load(f)
        self.assertEqual(stored["windows"]["five_hour"],
                         {"utilization": 0.4, "resets_at": CLAUDE_5H_RESET, "status": "allowed",
                          "recorded_at": CLAUDE_NOW})
        self.assertEqual([n for n in os.listdir(self.dir)], ["claude_limits.json"])
        reloaded = self._tracker().get_limits()
        self.assertEqual(reloaded["updated_at"], CLAUDE_NOW)
        self.assertAlmostEqual(reloaded["groups"]["claude"]["five_hour_remaining"], 0.6)
        self.assertAlmostEqual(reloaded["groups"]["claude"]["weekly_remaining"], 0.4)

    def test_unreadable_file_starts_unknown(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertFalse(self._tracker().claude_group()["known"])

    def test_missing_window_falls_back_to_the_top_level_and_keeps_the_other(self):
        tracker = self._tracker()
        tracker.record(_rate_limit_info(five_hour=0.25, seven_day=0.5))
        # The next event names only the weekly window, at the top level.
        tracker.record({"status": "allowed", "resetsAt": CLAUDE_WEEK_RESET, "rateLimitType": "seven_day",
                        "utilization": 0.55})
        group = tracker.claude_group()
        self.assertAlmostEqual(group["weekly_remaining"], 0.45)
        self.assertAlmostEqual(group["five_hour_remaining"], 0.75)
        # A first event with one window only: the other one is unused, as far as the tracker knows.
        os.remove(self.path)
        fresh = self._tracker()
        fresh.record({"status": "allowed", "resetsAt": CLAUDE_5H_RESET, "rateLimitType": "five_hour",
                      "utilization": 0.3, "unifiedWindows": {}})
        group = fresh.claude_group()
        self.assertTrue(group["known"])
        self.assertAlmostEqual(group["five_hour_remaining"], 0.7)
        self.assertEqual((group["weekly_remaining"], group["weekly_reset_ts"]), (1.0, None))

    def test_window_without_reset_time_expires_after_its_own_length(self):
        tracker = self._tracker()
        tracker.record({"rateLimitType": "five_hour", "utilization": 1.0, "status": "rejected"})
        self.assertEqual(tracker.claude_group()["five_hour_remaining"], 0.0)
        self.now += 5 * 3600 + 1
        self.assertEqual(tracker.claude_group()["five_hour_remaining"], 1.0)

    def test_event_without_a_known_window_changes_nothing(self):
        tracker = self._tracker()
        tracker.record({"status": "allowed", "rateLimitType": "overage", "utilization": 0.5})
        tracker.record("garbage")
        self.assertFalse(tracker.claude_group()["known"])
        self.assertFalse(os.path.exists(self.path))

    def test_top_level_rejected_marks_its_window(self):
        info = _rate_limit_info(seven_day_status="rejected")
        info["unifiedWindows"]["seven_day"]["status"] = "allowed_warning"
        self.assertEqual(parse_claude_rate_limit(info)["seven_day"]["status"], "rejected")

    def test_usage_limit_reset(self):
        self.assertEqual(usage_limit_reset(_rate_limit_info(), failed=True), (False, None))
        self.assertEqual(usage_limit_reset(None, failed=True), (False, None))
        rejected = _rate_limit_info(five_hour_status="rejected")
        self.assertEqual(usage_limit_reset(rejected, failed=False), (True, CLAUDE_5H_RESET))
        full = _rate_limit_info(seven_day=1.0)
        self.assertEqual(usage_limit_reset(full, failed=True), (True, CLAUDE_WEEK_RESET))
        self.assertEqual(usage_limit_reset(full, failed=False), (False, None))
        other = {"status": "rejected", "rateLimitType": "seven_day_opus", "resetsAt": 42, "utilization": 1.0}
        self.assertEqual(usage_limit_reset(other, failed=True), (True, 42))


class TestClaudeWorkerEndpoints(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="llm-router-test-claude-")
        self.tracker = ClaudeLimitsTracker(storage_path=os.path.join(self.dir, "claude_limits.json"))
        app = Flask(__name__)
        app.register_blueprint(create_claude_blueprint(self.tracker, _claude_cfg(timeout=300)))
        self.client = app.test_client()
        now = int(time.time())
        self.five_hour_reset, self.week_reset = now + 3600, now + 7200

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _info(self, **kw):
        return _rate_limit_info(five_hour_reset=self.five_hour_reset, seven_day_reset=self.week_reset, **kw)

    def test_limits_answer_200_before_any_run(self):
        res = self.client.get("/claude/limits")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["groups"]["claude"]["known"], False)
        self.assertEqual(res.get_json()["groups"]["claude"]["five_hour_remaining"], 1.0)

    def test_chat_ignores_request_model_caps_timeout_and_teaches_the_tracker(self):
        out = _claude_stdout(rate_limits=[self._info(five_hour=0.2, seven_day=0.6)])
        with patch("claude_executor.subprocess.run", return_value=_proc(out, stderr="")) as run:
            res = self.client.post("/claude/chat", json={"prompt": "p", "model": "Gemini 4 Hydrogen (High)",
                                                         "effort": "max", "timeout": 600,
                                                         "json_schema": CLAUDE_SCHEMA})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["model"], "claude-haiku-5-5")
        self.assertEqual(res.get_json()["structured_output"], {"answer": "pong"})
        cmd = run.call_args.args[0]
        self.assertEqual((cmd[cmd.index("--model") + 1], cmd[cmd.index("--effort") + 1]),
                         ("claude-haiku-5-5", "medium"))
        self.assertEqual(run.call_args.kwargs["timeout"], 300)
        group = self.client.get("/claude/limits").get_json()["groups"]["claude"]
        self.assertTrue(group["known"])
        self.assertAlmostEqual(group["five_hour_remaining"], 0.8)
        self.assertAlmostEqual(group["weekly_remaining"], 0.4)
        # The answer passes the router's check of a json_schema answer.
        from jsonschema import Draft202012Validator
        self.assertEqual(structured_output_refusal(res.get_data(), Draft202012Validator(CLAUDE_SCHEMA)),
                         ("SUCCESS", None))

    def test_bad_requests_are_400(self):
        self.assertEqual(self.client.post("/claude/chat", data="x").status_code, 400)
        self.assertEqual(self.client.post("/claude/chat", json={"prompt": " "}).status_code, 400)

    def test_usage_limit_refusal_carries_reset_the_router_understands(self):
        out = _claude_stdout(is_error=True, result="You've hit your limit", structured_output=None,
                             rate_limits=[self._info(seven_day=1.0, seven_day_status="rejected")])
        with patch("claude_executor.subprocess.run", return_value=_proc(out, returncode=1, stderr="")):
            res = self.client.post("/claude/chat", json={"prompt": "p", "json_schema": CLAUDE_SCHEMA})
        self.assertEqual(res.status_code, 429)
        self.assertIn("RESOURCE_EXHAUSTED: claude usage limit reached", res.get_json()["error"])
        seconds, named = quota_exhaustion(res.get_data(as_text=True))
        self.assertTrue(named)
        self.assertTrue(7100 <= seconds <= 7200, seconds)
        group = self.client.get("/claude/limits").get_json()["groups"]["claude"]
        self.assertTrue(group["limit_reached"])
        self.assertEqual(group["weekly_remaining"], 0.0)

    def test_failures_keep_the_codex_statuses_and_body_shape(self):
        import subprocess as sp
        cases = (
            (dict(return_value=_proc(_claude_stdout(is_error=True, result="auth failed", structured_output=None),
                                     returncode=1, stderr="")), 502),
            (dict(return_value=_proc("", returncode=2, stderr="boom")), 502),
            (dict(side_effect=sp.TimeoutExpired(cmd="claude", timeout=5)), 504),
            (dict(side_effect=OSError("no such binary")), 500),
        )
        for run_kwargs, status in cases:
            with patch("claude_executor.subprocess.run", **run_kwargs):
                res = self.client.post("/claude/chat", json={"prompt": "p"})
            self.assertEqual(res.status_code, status)
            self.assertEqual(set(res.get_json()), {"error", "details"})

    def test_failed_run_updates_the_tracker_too(self):
        out = _claude_stdout(is_error=True, result="auth failed", structured_output=None,
                             rate_limits=[self._info(five_hour=0.5)])
        with patch("claude_executor.subprocess.run", return_value=_proc(out, returncode=1, stderr="")):
            self.client.post("/claude/chat", json={"prompt": "p"})
        self.assertAlmostEqual(self.tracker.claude_group()["five_hour_remaining"], 0.5)


class TestClaudeConfig(unittest.TestCase):
    BASE = TestCodexConfig.BASE
    CLAUDE = {"enabled": True, "model": "claude-haiku-5-5", "effort": "medium", "timeout": 600}

    def _validate(self, **extra):
        data = dict(self.BASE, **extra)
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
            return validate_config_data(data)

    def _errors(self, **extra):
        return [m for lvl, m in self._validate(**extra) if lvl == "ERROR"]

    def _load(self, data):
        import yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(data, f)
            path = f.name
        try:
            with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                    patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                    patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
                return load_config(path)
        finally:
            os.remove(path)

    def test_valid_claude_section(self):
        self.assertEqual(self._errors(claude=self.CLAUDE), [])

    def test_every_claude_key_is_required(self):
        for key in ("model", "effort", "timeout"):
            section = {k: v for k, v in self.CLAUDE.items() if k != key}
            self.assertTrue(any(f"'claude.{key}'" in e for e in self._errors(claude=section)), key)

    def test_invalid_claude_values(self):
        for key, bad in (("effort", "extreme"), ("timeout", 0), ("timeout", 99999), ("timeout", True),
                         ("model", "  "), ("enabled", "maybe")):
            self.assertTrue(self._errors(claude=dict(self.CLAUDE, **{key: bad})), (key, bad))
        self.assertTrue(self._errors(claude="yes"))

    def test_every_documented_effort_is_accepted(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            self.assertEqual(self._errors(claude=dict(self.CLAUDE, effort=effort)), [], effort)

    def test_claude_needs_worker_mode_and_binary(self):
        data = dict(self.BASE, is_worker=False, workers=[{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}],
                    claude=self.CLAUDE)
        with patch("config.resolve_claude_binary", return_value=None):
            errors = [m for lvl, m in validate_config_data(data) if lvl == "ERROR"]
        self.assertTrue(any("is_worker" in e for e in errors))
        self.assertTrue(any("claude CLI was not found" in e for e in errors))

    def test_absent_or_disabled_section_is_off_and_silent(self):
        self.assertIsNone(self._load(dict(self.BASE)).claude)
        self.assertIsNone(self._load(dict(self.BASE, claude={"enabled": False})).claude)
        self.assertFalse(any("laude" in m for _, m in self._validate()))

    def test_hybrid_with_claude_offers_local_claude(self):
        cfg = self._load(dict(self.BASE, codex=TestCodexConfig.CODEX, claude=self.CLAUDE,
                              workers=[{"host": "w1.example.com", "user": "u", "password": "p", "enabled": True},
                                       {"host": "w1.example.com", "user": "u", "password": "p",
                                        "backend": "claude", "enabled": True}]))
        self.assertEqual([w.name for w in cfg.workers],
                         ["local", "local-codex", "local-claude", "w1.example.com", "claude@w1.example.com"])
        local_claude = cfg.workers[2]
        self.assertEqual(local_claude.backend, "claude")
        self.assertEqual(local_claude.chat_url, "http://127.0.0.1:8799/claude/chat")
        self.assertEqual(local_claude.limits_url, "http://127.0.0.1:8799/claude/limits")
        self.assertEqual((local_claude.user, local_claude.password), ("selfuser", "selfpass"))
        self.assertEqual(cfg.workers[4].limits_url, "https://w1.example.com/claude/limits")
        self.assertEqual((cfg.claude.binary, cfg.claude.model, cfg.claude.effort, cfg.claude.timeout),
                         ("/usr/bin/claude", "claude-haiku-5-5", "medium", 600))
        self.assertFalse(cfg.rotation)

    def test_claude_worker_is_allowed_in_both_modes(self):
        w = {"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}
        for mode in ({}, {"rotation": {"enabled": True}}):
            self.assertEqual(self._errors(claude=self.CLAUDE, **mode), [])
            self.assertEqual(self._errors(workers=[dict(w, backend="claude")], **mode), [])

    def test_router_polls_claude_endpoint_and_ranks_by_claude_quota(self):
        target = WorkerTarget("local-claude", "u", "p", url="http://127.0.0.1:8799", backend="claude")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"groups": {"claude": {"weekly_remaining": 0.12, "five_hour_remaining": 0.89}}}
        with patch("requests.get", return_value=resp) as get:
            st = poll_worker_limits(target)
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8799/claude/limits")
        self.assertEqual(st.quota("gemini"), (0.12, 0.89))
        self.assertEqual(st.quota("claude_gpt"), (0.12, 0.89))
        self.assertEqual(select_best_workers([st], "gemini")[0][1], 0.89)
        self.assertEqual(st.to_dict(), {"host": "local-claude", "backend": "claude", "online": True,
                                        "status_code": 200, "error": None,
                                        "quotas": {"claude": {"weekly_remaining": 0.12, "five_hour_remaining": 0.89}}})
        st.claude_weekly = 0.0
        self.assertEqual(select_best_workers([st], "gemini"), [])


# ---------------------------------------------------------------------------------------------------------------
# Rotation mode: one ring over all workers
# ---------------------------------------------------------------------------------------------------------------

from router import ROTATION_ATTEMPTS, WorkerRotation  # noqa: E402


class _RotationHarness:
    """The hybrid node's own agy L, Codex C and Claude K, then two remote agy workers G1 and G2, in the order
    load_config gives them, behind a router in rotation mode."""

    AUTH = {"Authorization": "Basic " + base64.b64encode(b"admin:adminpass").decode("ascii")}
    RING = ["L", "C", "K", "G1", "G2"]

    def setUp(self):
        self.local = WorkerTarget("local", "u", "p", url="http://127.0.0.1:8799")
        self.c = WorkerTarget("local-codex", "u", "p", url="http://127.0.0.1:8799", backend="codex")
        self.k = WorkerTarget("local-claude", "u", "p", url="http://127.0.0.1:8799", backend="claude")
        self.g = [WorkerTarget(f"g{i}.example.com", "u", "p") for i in (1, 2)]
        self.workers = [self.local, self.c, self.k] + self.g
        self.label = {"local": "L", "local-codex": "C", "local-claude": "K", "g1.example.com": "G1",
                      "g2.example.com": "G2", "openai-fallback": "F"}
        self.by_url = {w.chat_url: w.name for w in self.workers}
        self.quota = {w.name: 0.9 for w in self.workers}
        self.offline = set()
        self.refusing = {}  # worker name -> (HTTP status, body)
        self.posted = []
        self.bodies = []
        self.now = 1_800_000_000.0

    def _app(self, rotation=True, fallback=True, workers=None):
        from app import create_app
        cfg = AppConfig(
            is_worker=False, is_router=True, port=8799, user="admin", password="adminpass",
            default_model="Gemini 4 Hydrogen (High)", workers=workers or self.workers,
            fallback=FallbackConfig(api_key="sk-test") if fallback else None, rotation=rotation,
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
        if w.backend == "claude":
            return WorkerStatus(target=w, is_online=True, status_code=200, claude_weekly=1.0, claude_5h=q)
        return WorkerStatus(target=w, is_online=True, status_code=200, gemini_weekly=1.0, gemini_5h=q)

    def _post(self, url, **kwargs):
        name = self.by_url[url]
        self.posted.append(self.label[name])
        self.bodies.append(kwargs.get("json"))
        m = MagicMock()
        if name in self.refusing:
            m.status_code, m.text = self.refusing[name]
        else:
            m.status_code = 200
            m.content = b'{"status": "SUCCESS", "response": "ok"}'
            m.headers = {"Content-Type": "application/json"}
        return m

    def _responses(self, app, n, **body):
        out = []
        with patch("router.poll_worker_limits", side_effect=self._status), \
                patch("requests.post", side_effect=self._post), \
                patch("router.call_openai_fallback",
                      return_value={"status": "SUCCESS", "response": "fb", "source": "openai-fallback"}):
            for _ in range(n):
                out.append(app.test_client().post("/router/chat", json=dict({"prompt": "test"}, **body),
                                                  headers=self.AUTH))
        return out

    def _calls(self, app, n, **body):
        return [self.label[res.headers.get("X-Routed-Worker")] for res in self._responses(app, n, **body)]

    def _only(self, *names):
        for name in self.quota:
            if name not in names:
                self.quota[name] = 0.0


class TestRotationOrder(_RotationHarness, unittest.TestCase):
    def test_strict_ring_order_over_mixed_backends(self):
        self.assertEqual(self._calls(self._app(), 12), self.RING + self.RING + ["L", "C"])
        self.assertEqual(self.posted, self.RING + self.RING + ["L", "C"])

    def test_answer_headers_name_the_backend_group(self):
        responses = self._responses(self._app(), 3)
        self.assertEqual([(r.headers["X-Routed-Worker"], r.headers["X-Routed-Model-Group"]) for r in responses],
                         [("local", "gemini"), ("local-codex", "codex"), ("local-claude", "claude")])
        self.assertEqual(responses[0].headers["X-Routed-5h-Remaining"], "0.9000")

    def test_worker_without_quota_offline_or_in_cooldown_is_skipped(self):
        """However Claude drops out, the ring closes up over the other four and Claude gets no call."""
        def cooled(app):
            app.blueprints["router"].refusal_cooldown.record("local-claude", "HTTP 502: blocked")

        for make_dead in (lambda app: self.quota.__setitem__("local-claude", 0.0),
                          lambda app: self.offline.add("local-claude"),
                          cooled):
            self.setUp()
            app = self._app()
            make_dead(app)
            self.assertEqual(self._calls(app, 9), ["L", "C", "G1", "G2", "L", "C", "G1", "G2", "L"])
            self.assertNotIn("K", self.posted)

    def test_worker_back_takes_its_own_place_without_burst(self):
        """Claude is out while the pointer passes it, and back before the next pass: it is served at its own
        place of the ring, once per pass."""
        app = self._app()
        self.quota["local-claude"] = 0.0
        self.assertEqual(self._calls(app, 3), ["L", "C", "G1"])
        self.quota["local-claude"] = 0.9
        later = self._calls(app, 11)
        self.assertEqual(later, ["G2", "L", "C", "K", "G1", "G2", "L", "C", "K", "G1", "G2"])
        self.assertEqual(later.count("K"), 2)

    def test_cooldown_ends_and_the_worker_is_back(self):
        app = self._app()
        app.blueprints["router"].refusal_cooldown.record("local-codex", "HTTP 502: blocked")
        self.assertEqual(self._calls(app, 4), ["L", "K", "G1", "G2"])
        self.now += 15 * 60 + 1
        self.assertEqual(self._calls(app, 3), ["L", "C", "K"])

    def test_codex_429_with_reset_keeps_it_out_until_the_reset(self):
        self.refusing["local-codex"] = (429, '{"error": "RESOURCE_EXHAUSTED: codex usage limit reached: You\'ve '
                                             'hit your usage limit. Resets in 7200s."}')
        app = self._app()
        self.assertEqual(self._calls(app, 2), ["L", "K"])
        self.assertEqual(self.posted, ["L", "C", "K"])
        exhausted = app.blueprints["router"].refusal_cooldown.exhausted()
        self.assertEqual([e["host"] for e in exhausted], ["local-codex"])
        self.assertEqual(self._calls(app, 5), ["G1", "G2", "L", "K", "G1"])
        self.assertEqual(self.posted.count("C"), 1)
        del self.refusing["local-codex"]
        self.now += 7199
        self.assertEqual(self._calls(app, 2), ["G2", "L"])
        self.assertEqual(self._calls(app, 1), ["K"])
        self.now += 2
        self.assertEqual(self._calls(app, 3), ["G1", "G2", "L"])
        self.assertEqual(self._calls(app, 2), ["C", "K"])

    def test_claude_429_with_reset_keeps_it_out_until_the_reset(self):
        self.refusing["local-claude"] = (429, '{"error": "RESOURCE_EXHAUSTED: claude usage limit reached: You\'ve '
                                              'hit your limit Resets in 3600s.", "details": {}}')
        app = self._app()
        self.assertEqual(self._calls(app, 3), ["L", "C", "G1"])
        self.assertEqual(self.posted, ["L", "C", "K", "G1"])
        exhausted = app.blueprints["router"].refusal_cooldown.exhausted()
        self.assertEqual([e["host"] for e in exhausted], ["local-claude"])
        self.assertEqual(self._calls(app, 4), ["G2", "L", "C", "G1"])
        self.assertEqual(self.posted.count("K"), 1)
        del self.refusing["local-claude"]
        self.now += 3601
        self.assertEqual(self._calls(app, 4), ["G2", "L", "C", "K"])
        # A quota exhaustion does not degrade /health.
        self.assertEqual(app.test_client().get("/health").get_json()["status"], "ok")

    def test_refusal_goes_to_the_next_worker_second_refusal_to_the_fallback(self):
        self.assertEqual(ROTATION_ATTEMPTS, 2)
        self.refusing["local"] = (502, '{"error": "agy failed", "details": {"stderr": "Eligibility check failed"}}')
        app = self._app()
        self.assertEqual(self._calls(app, 1), ["C"])
        self.assertEqual(self.posted, ["L", "C"])
        cooling = [c["host"] for c in app.blueprints["router"].refusal_cooldown.active()]
        self.assertEqual(cooling, ["local"])
        self.posted.clear()
        # The refused worker is skipped by the next calls at once.
        self.assertEqual(self._calls(app, 4), ["K", "G1", "G2", "C"])
        # Two refusals in a row: fallback after exactly two worker calls, the rest of the ring is not tried.
        self.refusing["local-claude"] = (502, "boom")
        self.refusing["g1.example.com"] = (502, "boom")
        self.posted.clear()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.assertEqual(self.posted, ["K", "G1"])
        self.posted.clear()
        self.assertEqual(self._calls(app, 2), ["G2", "C"])

    def test_two_refusals_without_fallback_are_502_with_the_last_refusal(self):
        self.refusing["local"] = (502, "boom")
        self.refusing["local-codex"] = (503, "busy")
        res = self._responses(self._app(fallback=False), 1)[0]
        self.assertEqual(res.status_code, 502)
        self.assertEqual(res.get_json()["error"], "The worker failed to process the request")
        self.assertIn("local-codex returned HTTP 503", res.get_json()["worker_error"])
        self.assertEqual(self.posted, ["L", "C"])

    def test_single_eligible_worker_refuses_then_fallback_after_one_attempt(self):
        self._only("local-claude")
        self.refusing["local-claude"] = (502, "boom")
        self.assertEqual(self._calls(self._app(), 1), ["F"])
        self.assertEqual(self.posted, ["K"])

    def test_nobody_eligible_goes_to_the_fallback(self):
        self._only()
        self.assertEqual(self._calls(self._app(), 2), ["F", "F"])
        self.assertEqual(self.posted, [])

    def test_nobody_eligible_without_fallback_is_503(self):
        self._only()
        res = self._responses(self._app(fallback=False), 1)[0]
        self.assertEqual(res.status_code, 503)
        self.assertEqual(res.get_json()["error"], "No available workers with sufficient quota")
        self.assertEqual(len(res.get_json()["workers_summary"]), 5)
        self.assertEqual(self.posted, [])

    def test_request_naming_a_model_keeps_the_ring_and_forwards_the_model(self):
        """A named model changes only which quota of an agy worker counts (here its claude_gpt group, empty);
        Codex and Claude workers stay in the ring on their own quota and answer with their configured model."""
        app = self._app()
        self.assertEqual(self._calls(app, 4, model="Claude Opus 5 (Thinking)"), ["C", "K", "C", "K"])
        self.assertTrue(all(body["model"] == "Claude Opus 5 (Thinking)" for body in self.bodies))
        self.posted.clear()
        self.assertEqual(self._calls(app, 3, model="Gemini 4 Hydrogen (Low)"), ["G1", "G2", "L"])

    def test_restart_starts_from_the_first_worker(self):
        self.assertEqual(self._calls(self._app(), 3), ["L", "C", "K"])
        self.assertEqual(self._calls(self._app(), 3), ["L", "C", "K"])

    def test_health_and_status_show_the_mode_and_every_backend(self):
        self.refusing["local-claude"] = (502, "boom")
        app = self._app()
        self._calls(app, 3)
        health = app.test_client().get("/health").get_json()
        self.assertEqual(health["mode"], "rotation")
        self.assertEqual([c["host"] for c in health["workers_in_cooldown"]], ["local-claude"])
        self.assertEqual(health["workers_total"], 5)
        with patch("router.poll_worker_limits", side_effect=self._status):
            status = app.test_client().get("/router/status", headers=self.AUTH).get_json()
        self.assertEqual(status["mode"], "rotation")
        self.assertEqual(sorted(w.get("backend", "agy") for w in status["workers"]),
                         ["agy", "agy", "agy", "claude", "codex"])

    def test_mode_off_keeps_the_ordinary_selection(self):
        """Rotation off: fewest in flight, then highest 5h quota; no retry after a refusal; no mode key.
        Codex and Claude workers are ranked like any other."""
        self.quota["g2.example.com"] = 0.99
        app = self._app(rotation=False)
        self.assertIsNone(app.blueprints["router"].rotation)
        self.assertEqual(self._calls(app, 3), ["G2", "G2", "G2"])
        self.quota["local-claude"] = 1.0
        self.assertEqual(self._calls(app, 2), ["K", "K"])
        self.refusing["local-claude"] = (502, "boom")
        self.posted.clear()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.assertEqual(self.posted, ["K"])
        self.assertNotIn("mode", app.test_client().get("/health").get_json())
        with patch("router.poll_worker_limits", side_effect=self._status):
            status = app.test_client().get("/router/status", headers=self.AUTH).get_json()
        self.assertNotIn("mode", status)


class TestRotationConcurrency(_RotationHarness, unittest.TestCase):
    def test_ring_skips_and_keeps_places(self):
        ring = WorkerRotation(self.workers)
        self.assertEqual(ring.names, ["local", "local-codex", "local-claude", "g1.example.com", "g2.example.com"])
        busy = {"local-codex"}
        picks = [ring.next_worker(lambda n: n not in busy) for _ in range(5)]
        self.assertEqual(picks, ["local", "local-claude", "g1.example.com", "g2.example.com", "local"])
        busy.clear()
        self.assertEqual(ring.next_worker(lambda n: True), "local-codex")
        pointer = ring.pointer
        self.assertIsNone(ring.next_worker(lambda n: False))
        self.assertEqual(ring.pointer, pointer)
        self.assertIsNone(WorkerRotation([]).next_worker(lambda n: True))

    def test_acquire_rotated_excludes_and_counts_in_flight(self):
        ranked = [(self._status(w), 0.9) for w in self.workers]
        load, ring = WorkerLoad(), WorkerRotation(self.workers)
        first = load.acquire_rotated(ranked, ring)
        second = load.acquire_rotated(ranked, ring, exclude=("local-codex",))
        self.assertEqual((first[0].target.name, second[0].target.name), ("local", "local-claude"))
        self.assertEqual(load.inflight, {"local": 1, "local-claude": 1})
        self.assertIsNone(load.acquire_rotated(ranked[:1], ring, exclude=("local",)))
        self.assertIsNone(load.acquire_rotated([], ring))
        load.release("local")
        load.release("local-claude")
        self.assertEqual(load.inflight, {"local": 0, "local-claude": 0})

    def test_ten_threads_never_share_a_turn(self):
        """10 threads x 1000 calls over the ring of five: every turn is taken exactly once, so the shares are
        exact."""
        ranked = [(self._status(w), 0.9) for w in self.workers]
        load, ring = WorkerLoad(), WorkerRotation(self.workers)
        picks = []
        picks_lock = threading.Lock()
        barrier = threading.Barrier(10)

        def worker():
            barrier.wait()
            for _ in range(1000):
                item = load.acquire_rotated(ranked, ring)
                name = item[0].target.name
                with picks_lock:
                    picks.append(name)
                load.release(name)

        import sys
        # Switch threads as often as possible, so an unlocked read-modify-write of the pointer would show.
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
        self.assertEqual(len(picks), 10000)
        for w in self.workers:
            self.assertEqual(picks.count(w.name), 2000)
        self.assertEqual(ring.pointer, 0)
        self.assertTrue(all(v == 0 for v in load.inflight.values()))

    def test_eight_simultaneous_callers_all_go_to_the_one_eligible_worker_at_once(self):
        """Nothing is capped and nobody waits: with one eligible worker, 8 concurrent calls are all in flight on
        it together (the worker's answer is held until all 8 have arrived), and the count returns to 0."""
        self._only("local-codex")
        app = self._app()
        load = app.blueprints["router"].worker_load
        seen = {"inflight": []}
        # The action runs once, when the 8th call has arrived and before any of them is let go.
        together = threading.Barrier(8, action=lambda: seen["inflight"].append(load.inflight["local-codex"]))
        answered = []
        answered_lock = threading.Lock()

        def post(url, **kwargs):
            together.wait(timeout=20)  # broken unless all 8 calls are inside the worker at the same time
            return self._post(url, **kwargs)

        def caller():
            res = app.test_client().post("/router/chat", json={"prompt": "test"}, headers=self.AUTH)
            with answered_lock:
                answered.append((res.status_code, res.headers.get("X-Routed-Worker")))

        with patch("router.poll_worker_limits", side_effect=self._status), \
                patch("requests.post", side_effect=post), \
                patch("router.call_openai_fallback", side_effect=AssertionError("fallback must not be called")):
            threads = [threading.Thread(target=caller) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(answered, [(200, "local-codex")] * 8)
        self.assertEqual(seen["inflight"], [8])
        self.assertEqual(load.inflight["local-codex"], 0)


class TestRotationConfig(unittest.TestCase):
    BASE = TestCodexConfig.BASE
    WORKER = {"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}
    REMOVED = "removed in favour of 'rotation'"

    def _validate(self, **extra):
        data = dict(self.BASE, **extra)
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
            return validate_config_data(data)

    def _errors(self, **extra):
        return [m for lvl, m in self._validate(**extra) if lvl == "ERROR"]

    def _load(self, data):
        import yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(data, f)
            path = f.name
        try:
            with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                    patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                    patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
                return load_config(path)
        finally:
            os.remove(path)

    def test_rotation_on(self):
        results = self._validate(rotation={"enabled": True})
        self.assertEqual([m for lvl, m in results if lvl == "ERROR"], [])
        self.assertIn(("OK", "Rotation mode: on, every call takes the next worker of one ring over all workers."),
                      results)

    def test_rotation_absent_or_disabled_is_off(self):
        self.assertIn(("OK", "Rotation mode: off (no 'rotation' section)."), self._validate())
        self.assertIn(("OK", "Rotation mode: explicitly off (enabled: false)."),
                      self._validate(rotation={"enabled": False}))
        self.assertFalse(self._load(dict(self.BASE)).rotation)
        self.assertFalse(self._load(dict(self.BASE, rotation={"enabled": False})).rotation)
        # A worker-only node says nothing about a mode it cannot have.
        self.assertFalse(any("Rotation" in m for _, m in self._validate(is_router=False)))

    def test_rotation_validated(self):
        self.assertTrue(any("'rotation' must be a dictionary" in e for e in self._errors(rotation=True)))
        self.assertTrue(any("'rotation.enabled' must be true/false" in e
                            for e in self._errors(rotation={"enabled": "x"})))
        self.assertTrue(any("'rotation.enabled' must be true/false" in e for e in self._errors(rotation={})))
        errors = self._errors(is_router=False, rotation={"enabled": True})
        self.assertTrue(any("'rotation' is enabled but 'is_router' is false" in e for e in errors))

    def test_hybrid_ring_order_is_local_targets_first(self):
        cfg = self._load(dict(self.BASE, codex=TestCodexConfig.CODEX, claude=TestClaudeConfig.CLAUDE,
                              rotation={"enabled": True},
                              workers=[self.WORKER, dict(self.WORKER, backend="claude"),
                                       dict(self.WORKER, host="w2.example.com", backend="codex")]))
        self.assertTrue(cfg.rotation)
        self.assertEqual(WorkerRotation(cfg.workers).names,
                         ["local", "local-codex", "local-claude", "w1.example.com", "claude@w1.example.com",
                          "codex@w2.example.com"])
        self.assertFalse(hasattr(cfg.workers[0], "max_inflight"))

    def test_every_removed_key_is_an_error_naming_it(self):
        cases = (
            (dict(interleave={"enabled": True, "codex_every": 2}), "'interleave' was"),
            (dict(interleave={"enabled": False}), "'interleave' was"),
            (dict(priority={"enabled": True, "order": ["gemini", "codex"]}), "'priority' was"),
            (dict(codex=dict(TestCodexConfig.CODEX, max_inflight=3)), "'codex.max_inflight' was"),
            (dict(codex={"enabled": False, "max_inflight": 3}), "'codex.max_inflight' was"),
            (dict(claude=dict(TestClaudeConfig.CLAUDE, max_inflight=2)), "'claude.max_inflight' was"),
            (dict(workers=[self.WORKER, dict(self.WORKER, backend="codex", max_inflight=3)]),
             "Worker #2 'max_inflight' was"),
        )
        for extra, named in cases:
            for mode in ({}, {"rotation": {"enabled": True}}):
                errors = self._errors(**extra, **mode)
                self.assertEqual(len(errors), 1, (extra, errors))
                self.assertIn(named, errors[0])
                self.assertIn(self.REMOVED, errors[0])

    def test_removed_keys_are_refused_on_a_worker_only_node_too(self):
        errors = self._errors(is_router=False, codex=dict(TestCodexConfig.CODEX, max_inflight=3))
        self.assertEqual(len(errors), 1)
        self.assertIn("'codex.max_inflight' was removed", errors[0])

    def test_config_of_the_old_interleave_setup_does_not_load(self):
        """What production carries today: `interleave` and `codex.max_inflight`. Both are named at once."""
        data = dict(self.BASE, codex=dict(TestCodexConfig.CODEX, max_inflight=3),
                    interleave={"enabled": True, "codex_every": 2})
        with self.assertRaises(ValueError) as ctx:
            self._load(data)
        message = str(ctx.exception)
        self.assertIn("'interleave' was removed in favour of 'rotation'", message)
        self.assertIn("'codex.max_inflight' was removed in favour of 'rotation'", message)
        # The same file with the two keys taken out and rotation set loads.
        cfg = self._load(dict(self.BASE, codex=TestCodexConfig.CODEX, rotation={"enabled": True}))
        self.assertEqual([w.name for w in cfg.workers], ["local", "local-codex"])
        self.assertTrue(cfg.rotation)


# ---------------------------------------------------------------------------------------------------------------
# Hot switches: every component is switched off and on in config.yaml without a restart
# ---------------------------------------------------------------------------------------------------------------

from collections import Counter  # noqa: E402


class TestSwitchConfig(unittest.TestCase):
    """The uniform `enabled` key: required for the node's agy backend and for every `workers` entry."""

    BASE = TestCodexConfig.BASE
    WORKER = {"host": "w1.example.com", "user": "u", "password": "p", "enabled": True}

    def _errors(self, binary="/usr/bin/agy", **extra):
        with patch("config.resolve_agy_binary", return_value=binary), \
                patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
            return [m for lvl, m in validate_config_data(dict(self.BASE, **extra)) if lvl == "ERROR"]

    def _build(self, **extra):
        from config import build_config
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"), \
                patch("config.resolve_codex_binary", return_value="/usr/bin/codex"), \
                patch("config.resolve_claude_binary", return_value="/usr/bin/claude"):
            return build_config(dict(self.BASE, **extra))

    def test_worker_entry_without_enabled_is_an_error(self):
        entry = {k: v for k, v in self.WORKER.items() if k != "enabled"}
        errors = self._errors(workers=[self.WORKER, entry, dict(entry, enabled="maybe")])
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("Worker #2 'enabled' is required", errors[0])
        self.assertIn("Worker #3 'enabled' is required", errors[1])
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            results = validate_config_data(dict(self.BASE, workers=[self.WORKER, dict(self.WORKER, enabled=False)]))
        self.assertIn(("OK", "Worker #2 is switched off (enabled: false)."), results)
        self.assertEqual([m for lvl, m in results if lvl == "ERROR"], [])

    def test_worker_node_without_agy_section_is_an_error(self):
        base = {k: v for k, v in self.BASE.items() if k != "agy"}
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            errors = [m for lvl, m in validate_config_data(base) if lvl == "ERROR"]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("'agy' is required when 'is_worker' is true", errors[0])

    def test_agy_section_validated(self):
        self.assertTrue(any("'agy' must be a dictionary" in e for e in self._errors(agy=True)))
        self.assertTrue(any("'agy.enabled' must be true/false" in e for e in self._errors(agy={})))
        self.assertTrue(any("'agy.enabled' must be true/false" in e for e in self._errors(agy={"enabled": "x"})))
        errors = self._errors(is_worker=False, workers=[self.WORKER])
        self.assertTrue(any("'agy' is enabled but 'is_worker' is false" in e for e in errors))
        # A router-only node needs no agy section, and may carry a switched-off one.
        base = {k: v for k, v in self.BASE.items() if k != "agy"}
        for agy in ({}, {"agy": {"enabled": False}}):
            data = dict(base, is_worker=False, workers=[self.WORKER], **agy)
            self.assertEqual([m for lvl, m in validate_config_data(data) if lvl == "ERROR"], [])

    def test_agy_binary_is_needed_only_while_agy_is_switched_on(self):
        self.assertTrue(any("requires 'agy' CLI" in e for e in self._errors(binary=None)))
        self.assertEqual(self._errors(binary=None, agy={"enabled": False}), [])

    def test_components_list_every_configured_component_in_config_order(self):
        cfg = self._build(
            codex={"enabled": False}, claude=TestClaudeConfig.CLAUDE,
            workers=[self.WORKER, dict(self.WORKER, host="w2.example.com", backend="codex", enabled=False)],
            fallback={"enabled": True, "api_key": "sk-test-not-a-real-key"},
        )
        self.assertEqual(cfg.components, [
            ("local", True), ("local-codex", False), ("local-claude", True),
            ("w1.example.com", True), ("codex@w2.example.com", False), ("fallback", True),
        ])
        # The targets the router routes to are only the ones that are on.
        self.assertEqual([w.name for w in cfg.workers], ["local", "local-claude", "w1.example.com"])
        self.assertTrue(cfg.agy)

    def test_switched_off_agy_and_fallback_are_listed_as_off(self):
        cfg = self._build(agy={"enabled": False}, fallback={"enabled": False})
        self.assertEqual(cfg.components, [("local", False), ("fallback", False)])
        self.assertEqual(cfg.workers, [])
        self.assertFalse(cfg.agy)
        self.assertIsNone(cfg.fallback)

    def test_example_config_carries_every_required_switch(self):
        from config import BASE_DIR, build_config, read_config_data
        data = read_config_data(os.path.join(BASE_DIR, "config.example.yaml"))
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            self.assertEqual(build_config(data).components, [("local", True)])
        with patch("config.resolve_agy_binary", return_value="/usr/bin/agy"):
            router = build_config(dict(data, is_router=True))
        self.assertEqual(router.components, [("local", True), ("llm1.example.com", True), ("llm2.example.com", True),
                                             ("fallback", False)])


class TestRotationMembership(unittest.TestCase):
    """WorkerRotation.set_workers: the pointer across a change of the ring's members."""

    def _ring(self, *names):
        return WorkerRotation([WorkerTarget(name, "u", "p") for name in names])

    def _take(self, ring, n):
        return [ring.next_worker(lambda name: True) for _ in range(n)]

    def test_pointer_stays_on_the_worker_in_turn_when_another_leaves(self):
        ring = self._ring("a", "b", "c", "d")
        self.assertEqual(self._take(ring, 2), ["a", "b"])  # c is next
        ring.set_workers(["a", "c", "d"])  # b, just served, leaves
        self.assertEqual(self._take(ring, 6), ["c", "d", "a", "c", "d", "a"])
        ring.set_workers(["c", "d"])  # a, served last, leaves: c is still next
        self.assertEqual(self._take(ring, 3), ["c", "d", "c"])

    def test_pointer_moves_to_the_next_remaining_worker_when_the_one_in_turn_leaves(self):
        ring = self._ring("a", "b", "c", "d")
        self.assertEqual(self._take(ring, 2), ["a", "b"])  # c is next
        ring.set_workers(["a", "b", "d"])
        self.assertEqual(self._take(ring, 4), ["d", "a", "b", "d"])
        ring.set_workers(["b"])  # a was next and leaves, so does d: b is the first one after a still in the ring
        self.assertEqual(self._take(ring, 2), ["b", "b"])

    def test_a_worker_that_joins_is_served_at_its_place_without_skips_or_doubles(self):
        ring = self._ring("a", "c", "d")
        self.assertEqual(self._take(ring, 1), ["a"])  # c is next
        ring.set_workers(["a", "b", "c", "d"])  # b joins just before the pointer: it waits for the pointer
        self.assertEqual(self._take(ring, 8), ["c", "d", "a", "b", "c", "d", "a", "b"])
        ring.set_workers(["a", "b", "c", "d", "e"])  # e joins at the end while a is next
        self.assertEqual(self._take(ring, 5), ["c", "d", "e", "a", "b"])

    def test_off_and_on_again_between_two_calls_changes_nothing(self):
        ring = self._ring("a", "b", "c")
        self.assertEqual(self._take(ring, 1), ["a"])
        ring.set_workers(["a", "c"])
        ring.set_workers(["a", "b", "c"])  # b was next, left and is back: its turn went to c
        self.assertEqual(self._take(ring, 4), ["c", "a", "b", "c"])

    def test_empty_ring_and_back(self):
        ring = self._ring("a", "b")
        self.assertEqual(self._take(ring, 1), ["a"])
        ring.set_workers([])
        self.assertEqual(self._take(ring, 1), [None])
        ring.set_workers(["a", "b"])
        self.assertEqual(self._take(ring, 3), ["a", "b", "a"])


class _HotSwitchHarness(_RotationHarness):
    """The ring of _RotationHarness (the hybrid node's own agy L, Codex C and Claude K, remote G1 and G2) and a paid
    fallback F, built from a config.yaml in a temporary directory that the tests rewrite while the app runs.

    Nothing is restarted and no app is built twice: every change reaches the app through ConfigReloader.check, on
    the request path. Its clock is `self.tick`; `_write` moves it past the check interval."""

    CODEX = {"enabled": True, "model": "gpt-6-luna", "reasoning_effort": "high", "timeout": 600}
    CLAUDE = {"enabled": True, "model": "claude-haiku-5-5", "effort": "low", "timeout": 600}
    FALLBACK = {"enabled": True, "api_key": "sk-test-not-a-real-key", "model": "gpt-6-luna", "timeout": 60}
    G1 = {"host": "g1.example.com", "user": "u", "password": "p", "enabled": True}
    G2 = {"host": "g2.example.com", "user": "u", "password": "p", "enabled": True}
    IS_ROUTER = True

    def _config(self):
        return {
            "is_worker": True, "is_router": True, "default_model": "Gemini 4 Hydrogen (High)", "port": 8799,
            "user": "admin", "password": "adminpass", "agy": {"enabled": True}, "codex": dict(self.CODEX),
            "claude": dict(self.CLAUDE), "workers": [dict(self.G1), dict(self.G2)], "rotation": {"enabled": True},
            "fallback": dict(self.FALLBACK),
        }

    def setUp(self):
        super().setUp()
        from app import create_app
        from config import ConfigReloader
        self.dir = tempfile.mkdtemp(prefix="llm-router-test-hot-")
        self.addCleanup(__import__("shutil").rmtree, self.dir, ignore_errors=True)
        self.path = os.path.join(self.dir, "config.yaml")
        self.tick = 0.0
        self.stamp = 1_800_000_000 * 10 ** 9
        self.polled = []
        self.fallback_configs = []
        self.on_post = None
        self.loopback = False  # True: a call to the node's own backend really goes through its endpoint
        self.claude_trackers = []
        self.executed = []  # (backend, its setting from config) of every run of a local backend

        def claude_tracker():
            self.claude_trackers.append(ClaudeLimitsTracker(storage_path=os.path.join(self.dir, "claude_limits.json")))
            return self.claude_trackers[-1]

        def run(backend):
            def execute(setting, *args, **kwargs):
                self.executed.append((backend, setting))
                return {"status": "SUCCESS", "response": backend}
            return execute

        for target, kwargs in (
            ("config.resolve_agy_binary", {"return_value": "/usr/bin/agy"}),
            ("config.resolve_codex_binary", {"return_value": "/usr/bin/codex"}),
            ("config.resolve_claude_binary", {"return_value": "/usr/bin/claude"}),
            ("app.resolve_agy_binary", {"return_value": "/usr/bin/agy"}),
            ("app.LimitsTracker", {}),
            ("app.CodexLimitsTracker", {}),
            ("app.ClaudeLimitsTracker", {"side_effect": claude_tracker}),
            ("worker.execute_prompt", {"side_effect": lambda **kw: run("agy")(kw["agy_binary"])}),
            ("codex_executor.execute_codex_prompt", {"side_effect": run("codex")}),
            ("claude_executor.execute_claude_prompt", {"side_effect": run("claude")}),
        ):
            patcher = patch(target, **kwargs)
            setattr(self, "mock_" + target.split(".")[-1], patcher.start())
            self.addCleanup(patcher.stop)
        self.mock_LimitsTracker.return_value.get_limits.return_value = {"groups": {"gemini": {}}}
        self.mock_CodexLimitsTracker.return_value.get_limits.return_value = {"groups": {"codex": {}}}

        self.data = self._config()
        self._dump()
        self.reloader = ConfigReloader(self.path, clock=lambda: self.tick)
        self.app = create_app(self.reloader.config, reloader=self.reloader)
        self.client = self.app.test_client()
        if self.IS_ROUTER:
            self.app.blueprints["router"].refusal_cooldown.clock = lambda: self.now

    def _dump(self, text=None):
        import yaml
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text if text is not None else yaml.safe_dump(self.data))
        # A new version of the file whatever the file system's time step is.
        self.stamp += 10 ** 9
        os.utime(self.path, ns=(self.stamp, self.stamp))
        self.tick += 2.0

    def _write(self, **changes):
        """Rewrite config.yaml with top-level keys replaced (None removes one); the next request sees it."""
        for key, value in changes.items():
            if value is None:
                self.data.pop(key, None)
            else:
                self.data[key] = value
        self._dump()

    def _status(self, w, timeout=4.0):
        self.polled.append(w.name)
        return super()._status(w, timeout)

    def _post(self, url, **kwargs):
        name = self.by_url[url]
        if self.on_post is not None:
            self.on_post(name)
        if not (self.loopback and name.startswith("local")):
            return super()._post(url, **kwargs)
        self.posted.append(self.label[name])
        res = self.app.test_client().post(url[len("http://127.0.0.1:8799"):], json=kwargs["json"], headers=self.AUTH)
        return MagicMock(status_code=res.status_code, text=res.get_data(as_text=True), content=res.get_data(),
                         headers={"Content-Type": "application/json"})

    def _fallback(self, prompt, fb_config, json_schema=None, prompt_cache_key=None):
        self.fallback_configs.append(fb_config)
        return {"status": "SUCCESS", "response": "fb", "source": "openai-fallback"}

    def _responses(self, app, n, **body):
        out = []
        with patch("router.poll_worker_limits", side_effect=self._status), \
                patch("requests.post", side_effect=self._post), \
                patch("router.call_openai_fallback", side_effect=self._fallback):
            for _ in range(n):
                out.append(app.test_client().post("/router/chat", json=dict({"prompt": "test"}, **body),
                                                  headers=self.AUTH))
        return out

    def _health(self):
        return self.client.get("/health").get_json()

    def _component(self, name):
        return next(c for c in self._health()["components"] if c["name"] == name)

    def _switch_lines(self, logs, name):
        return [line.split(":", 2)[-1] for line in logs.output if f"Component {name} " in line]

    def _check_worker_switch(self, name, off, on):
        """Common to every kind of worker: switched off it takes no call and is not polled, the others share the
        calls evenly; switched on it is back in the ring; the log has one line per change, whatever the traffic."""
        label = self.label[name]
        others = [x for x in self.RING if x != label]
        self.assertEqual(self._calls(self.app, 5), self.RING)
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(**off)
            del self.polled[:]
            calls = self._calls(self.app, 8)
        self.assertEqual(Counter(calls), {x: 2 for x in others})
        self.assertNotIn(name, self.polled)
        self.assertEqual(self._switch_lines(logs, name), [f"Component {name} switched off by config"])
        self.assertEqual(self._component(name), {"name": name, "enabled": False, "state": "off by config"})
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(**on)
            calls = self._calls(self.app, 10)
        self.assertEqual(Counter(calls), {x: 2 for x in self.RING})
        self.assertEqual(self._switch_lines(logs, name), [f"Component {name} switched on by config"])
        self.assertEqual(self._component(name), {"name": name, "enabled": True})


class TestHotSwitchWorkers(_HotSwitchHarness, unittest.TestCase):
    """Each kind of worker is switched off and on while the app runs."""

    def test_local_agy_switched_off_and_on_without_restart(self):
        self._check_worker_switch("local", {"agy": {"enabled": False}}, {"agy": {"enabled": True}})

    def test_local_codex_switched_off_and_on_without_restart(self):
        self._check_worker_switch("local-codex", {"codex": dict(self.CODEX, enabled=False)}, {"codex": self.CODEX})

    def test_local_claude_switched_off_and_on_without_restart(self):
        self._check_worker_switch("local-claude", {"claude": dict(self.CLAUDE, enabled=False)},
                                  {"claude": self.CLAUDE})

    def test_remote_worker_switched_off_and_on_without_restart(self):
        self._check_worker_switch("g1.example.com", {"workers": [dict(self.G1, enabled=False), self.G2]},
                                  {"workers": [self.G1, self.G2]})

    def test_remote_worker_removed_and_added_without_restart(self):
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(workers=[self.G2])
            self.assertEqual(Counter(self._calls(self.app, 8)), {"L": 2, "C": 2, "K": 2, "G2": 2})
            self._write(workers=[self.G1, self.G2])
            self.assertEqual(Counter(self._calls(self.app, 10)), {x: 2 for x in self.RING})
        self.assertEqual(self._switch_lines(logs, "g1.example.com"),
                         ["Component g1.example.com removed by config",
                          "Component g1.example.com added by config, switched on"])

    def test_every_worker_switched_off_sends_calls_to_the_fallback(self):
        self._write(agy={"enabled": False}, codex={"enabled": False}, claude={"enabled": False},
                    workers=[dict(self.G1, enabled=False), dict(self.G2, enabled=False)])
        self.assertEqual(self._calls(self.app, 2), ["F", "F"])
        self.assertEqual(self.posted, [])
        health = self._health()
        self.assertIs(health["fallback_only"], True)
        self.assertEqual(health["workers_total"], 0)
        self.assertEqual(health["status"], "ok")  # off on purpose and the fallback is left: not a fault

    def test_every_worker_and_the_fallback_switched_off_is_degraded(self):
        self._write(agy={"enabled": False}, codex={"enabled": False}, claude={"enabled": False},
                    workers=[dict(self.G1, enabled=False), dict(self.G2, enabled=False)],
                    fallback=dict(self.FALLBACK, enabled=False))
        health = self._health()
        self.assertEqual((health["status"], health["fallback_only"]), ("degraded", True))

    def test_only_enabled_worker_in_cooldown_is_degraded_with_others_switched_off(self):
        self._write(agy={"enabled": False}, claude={"enabled": False},
                    workers=[dict(self.G1, enabled=False), dict(self.G2, enabled=False)])
        self.refusing = {"local-codex": (502, _RefusalHarness.ELIGIBILITY)}
        self._calls(self.app, 1)
        health = self._health()
        self.assertEqual((health["status"], health["fallback_only"]), ("degraded", True))

    def test_rotation_order_across_a_switch_has_no_skip_and_no_double(self):
        self.assertEqual(self._calls(self.app, 2), ["L", "C"])  # K is next
        self._write(codex=dict(self.CODEX, enabled=False))  # C, just served, leaves: K is still next
        self.assertEqual(self._calls(self.app, 5), ["K", "G1", "G2", "L", "K"])  # G1 is next
        self._write(claude=dict(self.CLAUDE, enabled=False), workers=[dict(self.G1, enabled=False), self.G2])
        self.assertEqual(self._calls(self.app, 3), ["G2", "L", "G2"])  # G1 was next and left: G2 takes the turn
        self._write(codex=self.CODEX, claude=self.CLAUDE, workers=[self.G1, self.G2])  # all back; L is next
        self.assertEqual(self._calls(self.app, 7), ["L", "C", "K", "G1", "G2", "L", "C"])

    def test_rotation_mode_is_switched_off_and_on_hot_and_keeps_its_pointer(self):
        self.assertEqual(self._calls(self.app, 2), ["L", "C"])
        self._write(rotation={"enabled": False})
        self.assertNotIn("mode", self._health())
        self.quota["g2.example.com"] = 0.99  # the ordinary selection: fewest in flight, then the highest 5h quota
        self.assertEqual(self._calls(self.app, 2), ["G2", "G2"])
        self._write(rotation={"enabled": True})
        self.assertEqual(self._health()["mode"], "rotation")
        self.assertEqual(self._calls(self.app, 3), ["K", "G1", "G2"])

    def test_call_in_flight_ends_on_the_configuration_it_began_with(self):
        """config.yaml switches Codex and the fallback off while a call is being answered by Codex, which refuses:
        that call still gets its retry on the next worker of its ring, and the one after it its fallback."""
        self.refusing = {"local-codex": (502, self.ELIGIBILITY), "local-claude": (502, self.ELIGIBILITY)}

        def switch_off_during_the_call(name):
            if name == "local-codex" and self.on_post is not None:
                self.on_post = None
                self._write(codex=dict(self.CODEX, enabled=False), fallback=dict(self.FALLBACK, enabled=False))
                self.reloader.check()  # what any other request does meanwhile

        self.assertEqual(self._calls(self.app, 1), ["L"])
        self.on_post = switch_off_during_the_call
        responses = self._responses(self.app, 1)
        self.assertEqual(self._component("local-codex")["enabled"], False)
        self.assertEqual(self._component("fallback")["enabled"], False)
        # Codex refused, Claude (the retry) refused, the fallback of the call's own configuration answered.
        self.assertEqual(self.posted, ["L", "C", "K"])
        self.assertEqual(responses[0].headers.get("X-Routed-Worker"), "openai-fallback")
        # The next call: no Codex, and after its two refusals no fallback.
        self.refusing["g1.example.com"] = (502, self.ELIGIBILITY)
        self.refusing["g2.example.com"] = (502, self.ELIGIBILITY)
        self.now += 3600  # Claude's cooldown is over
        res = self._responses(self.app, 1)[0]
        self.assertEqual(res.status_code, 502)
        self.assertNotIn("C", self.posted[3:])
        self.assertEqual(len(self.fallback_configs), 1)

    ELIGIBILITY = _RefusalHarness.ELIGIBILITY
    SWITCHED_OFF = '{"error": "The codex backend is switched off by config (codex.enabled)", "switched_off": true}'

    def test_reload_while_a_call_is_on_its_way_to_the_node_s_own_backend(self):
        """The call was given to Codex; the request that carries it to /codex/chat is the one that sees the new
        config.yaml. Codex's endpoint answers "switched off", which is no refusal: the call goes on to the next
        worker, the paid API is not called and Codex gets no cooldown that would outlive its switch-on."""
        self.loopback = True
        self.assertEqual(self._calls(self.app, 1), ["L"])  # C is next

        def switch_off_on_the_way(name):
            if name == "local-codex":
                self.on_post = None
                self._write(codex=dict(self.CODEX, enabled=False))

        self.on_post = switch_off_on_the_way
        res = self._responses(self.app, 1)[0]
        self.assertEqual((res.status_code, res.headers.get("X-Routed-Worker")), (200, "local-claude"))
        self.assertEqual(self.posted, ["L", "C", "K"])
        self.assertEqual([backend for backend, _ in self.executed], ["agy", "claude"])  # Codex ran nothing
        self.assertEqual(self.fallback_configs, [])
        health = self._health()
        self.assertEqual((health["status"], health["workers_in_cooldown"]), ("ok", []))
        self._write(codex=self.CODEX)
        self.assertEqual(self._calls(self.app, 5), ["G1", "G2", "L", "C", "K"])  # Codex is served at its next turn

    def test_switched_off_answer_of_a_worker_spends_no_attempt_and_starts_no_cooldown(self):
        """A remote node switched its backend off between the router's poll and its call."""
        self.refusing = {"local-codex": (503, self.SWITCHED_OFF), "local-claude": (502, self.ELIGIBILITY)}
        self.assertEqual(self._calls(self.app, 2), ["L", "G1"])
        # Codex: no attempt spent. Claude: the first attempt, refused. G1: the one retry of rotation mode.
        self.assertEqual(self.posted, ["L", "C", "K", "G1"])
        self.assertEqual([w["host"] for w in self._health()["workers_in_cooldown"]], ["local-claude"])
        self.assertEqual(self.fallback_configs, [])

    def test_switched_off_answer_in_the_ordinary_selection_goes_to_the_next_best_worker(self):
        self._write(rotation={"enabled": False})
        self.quota.update({"local-codex": 0.99, "g2.example.com": 0.95})
        self.refusing = {"local-codex": (503, self.SWITCHED_OFF)}
        self.assertEqual(self._calls(self.app, 1), ["G2"])
        self.assertEqual(self.posted, ["C", "G2"])
        self.assertEqual(self._health()["workers_in_cooldown"], [])
        self.assertEqual(self.fallback_configs, [])
        # An ordinary refusal still gets exactly one attempt, then the fallback.
        self.refusing = {"local-codex": (502, self.ELIGIBILITY)}
        self.assertEqual(self._calls(self.app, 1), ["F"])
        self.assertEqual(self.posted, ["C", "G2", "C"])

    def test_switched_off_answer_of_the_only_worker_fails_as_a_refusal(self):
        self._only("local-codex")
        self._write(fallback=None)
        self.refusing = {"local-codex": (503, self.SWITCHED_OFF)}
        res = self._responses(self.app, 1)[0]
        self.assertEqual(res.status_code, 502)
        self.assertEqual(res.get_json()["worker_error"], "Worker local-codex is switched off by its node's config")
        self.assertEqual(self._health()["workers_in_cooldown"], [])


class TestHotSwitchFallback(_HotSwitchHarness, unittest.TestCase):
    """`fallback.enabled: false` is "no paid API at all", hot."""

    def test_fallback_switched_off_and_on_when_no_worker_has_quota(self):
        self._only()  # nobody in the ring can take a call
        self.assertEqual(self._calls(self.app, 1), ["F"])
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(fallback=dict(self.FALLBACK, enabled=False))
            responses = self._responses(self.app, 3)
        self.assertEqual([r.status_code for r in responses], [503, 503, 503])
        self.assertEqual(responses[0].get_json()["error"], "No available workers with sufficient quota")
        self.assertEqual(len(self.fallback_configs), 1)  # the paid API was not called again
        self.assertEqual(self._switch_lines(logs, "fallback"), ["Component fallback switched off by config"])
        self.assertEqual(self._component("fallback"), {"name": "fallback", "enabled": False, "state": "off by config"})
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(fallback=self.FALLBACK)
            self.assertEqual(self._calls(self.app, 2), ["F", "F"])
        self.assertEqual(self._switch_lines(logs, "fallback"), ["Component fallback switched on by config"])
        self.assertEqual(self._component("fallback"), {"name": "fallback", "enabled": True})

    def test_switched_off_fallback_fails_as_a_router_without_one(self):
        """The errors are the ones of a config with no `fallback` section at all."""
        without = []
        for change in ({"fallback": dict(self.FALLBACK, enabled=False)}, {"fallback": None}):
            self._write(**change)
            self._only()
            no_worker = self._responses(self.app, 1)[0]
            self.quota = {w.name: 0.9 for w in self.workers}
            self.refusing = {w.name: (502, _RefusalHarness.ELIGIBILITY) for w in self.workers}
            refused = self._responses(self.app, 1)[0]
            self.refusing = {}
            self.now += 3600
            without.append([(no_worker.status_code, no_worker.get_json()["error"]),
                            (refused.status_code, refused.get_json()["error"])])
        self.assertEqual(without[0], [(503, "No available workers with sufficient quota"),
                                      (502, "The worker failed to process the request")])
        self.assertEqual(without[0], without[1])
        self.assertEqual(self.fallback_configs, [])

    def test_fallback_settings_are_applied_to_the_next_call(self):
        self._only()
        self._calls(self.app, 1)
        self._write(fallback=dict(self.FALLBACK, model="gpt-6-terra", timeout=90, reasoning_effort="low"))
        self._calls(self.app, 1)
        self.assertEqual([(c.model, c.timeout, c.reasoning_effort) for c in self.fallback_configs],
                         [("gpt-6-luna", 60, None), ("gpt-6-terra", 90, "low")])


class TestHotReload(_HotSwitchHarness, unittest.TestCase):
    """What a reload does with a file that is not valid, with keys that need a restart, and how often it looks."""

    def test_invalid_new_config_keeps_the_old_one_and_says_so_once(self):
        self.assertEqual(self._calls(self.app, 2), ["L", "C"])
        for broken in ("codex:\n  enabled: maybe\n", "key: [unclosed list", "- a\n- b\n"):
            with self.assertLogs("llm-router", level="INFO") as logs:
                self._dump(text=broken)
                for _ in range(3):
                    self.tick += 2.0  # every request looks at the file again
                    self._calls(self.app, 5)
            errors = [line for line in logs.output if line.startswith("ERROR")]
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("config.yaml changed but is not valid, the configuration in force stays as it was", errors[0])
            self.assertNotIn("\n", errors[0])
            self.assertFalse([line for line in logs.output if "Component" in line])
            self.assertIs(self._health()["config_rejected"], True)
            self.assertEqual(self._component("local-codex"), {"name": "local-codex", "enabled": True})
        # 45 calls on the old ring: nobody dropped out, nobody was skipped.
        self.assertEqual(Counter(self.posted), {"L": 10, "C": 10, "K": 9, "G1": 9, "G2": 9})
        # A valid file is taken again.
        self._write(codex=dict(self.CODEX, enabled=False))
        self.assertNotIn("C", self._calls(self.app, 8))
        self.assertNotIn("config_rejected", self._health())

    def test_deleted_config_file_keeps_the_configuration_in_force(self):
        with self.assertLogs("llm-router", level="ERROR") as logs:
            os.remove(self.path)
            self.tick += 2.0
            self.assertEqual(self._calls(self.app, 5), self.RING)
            self.tick += 2.0
            self.assertEqual(self._calls(self.app, 5), self.RING)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Config file not found", logs.output[0])

    def test_restart_only_key_change_warns_and_is_not_applied(self):
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(port=8800, password="another-test-pass", codex=dict(self.CODEX, enabled=False))
            self.assertEqual(self._calls(self.app, 4), ["L", "K", "G1", "G2"])  # the old password still opens the door
        warnings = [line.split(":", 2)[-1] for line in logs.output if line.startswith("WARNING")]
        self.assertEqual(warnings, [
            "config.yaml: 'port' changed, takes effect after restart; the value read at startup stays in force",
            "config.yaml: 'password' changed, takes effect after restart; the value read at startup stays in force",
        ])
        self.assertNotIn("another-test-pass", "\n".join(logs.output))
        # The hot part of the same edit is in force.
        self.assertEqual(self._switch_lines(logs, "local-codex"), ["Component local-codex switched off by config"])
        # The node's own targets keep the port and the password the process listens with.
        local = self.app.blueprints["router"].live.workers[0]
        self.assertEqual((local.base_url, local.password), ("http://127.0.0.1:8799", "adminpass"))
        self.assertEqual(self._health()["restart_pending"], ["port", "password"])
        wrong = {"Authorization": "Basic " + base64.b64encode(b"admin:another-test-pass").decode("ascii")}
        self.assertEqual(self.client.get("/router/status", headers=wrong).status_code, 401)
        # Back to the values the process runs with: nothing is pending.
        self._write(port=8799, password="adminpass")
        self._calls(self.app, 1)
        self.assertNotIn("restart_pending", self._health())

    def test_config_valid_only_after_a_restart_keeps_the_old_one(self):
        """The file turns the node into a worker-only one and drops the router's keys: valid as a file, not as a
        configuration of the running router."""
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(is_router=False, default_model=None, workers=None, rotation=None, fallback=None)
            self.assertEqual(self._calls(self.app, 5), self.RING)
        errors = [line for line in logs.output if line.startswith("ERROR")]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("valid only after a restart (it changes is_router), the configuration in force stays", errors[0])
        self.assertIs(self._health()["config_rejected"], True)

    def test_file_is_looked_at_at_most_once_a_second_and_read_only_when_it_changed(self):
        import config
        with patch("config.config_file_signature", wraps=config.config_file_signature) as stat, \
                patch("config.read_config_data", wraps=config.read_config_data) as read:
            self.tick += 0.5
            self._calls(self.app, 5)
            self.assertEqual((stat.call_count, read.call_count), (0, 0))  # half a second after the startup read
            self.tick += 0.6
            self._calls(self.app, 5)
            self.assertEqual((stat.call_count, read.call_count), (1, 0))  # one stat for five requests, no read
            # A change made within the second after a look is seen by the first request after that second.
            self._write(codex=dict(self.CODEX, enabled=False))
            self.tick -= 1.5
            self.assertIn("C", self._calls(self.app, 5))
            self.assertEqual((stat.call_count, read.call_count), (1, 0))
            self.tick += 1.5
            self.assertNotIn("C", self._calls(self.app, 5))
            self.assertEqual((stat.call_count, read.call_count), (2, 1))

    def test_touched_file_without_a_change_switches_nothing(self):
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._dump()
            self.assertEqual(self._calls(self.app, 5), self.RING)
        self.assertEqual([line.split(":", 2)[-1] for line in logs.output if "config.yaml" in line],
                         ["config.yaml reloaded without a restart: nothing that is applied hot changed"])
        self.assertFalse([line for line in logs.output if "Component" in line])

    def test_reload_names_the_changed_keys_and_never_a_value(self):
        with self.assertLogs("llm-router.config", level="INFO") as logs:
            self._write(fallback=dict(self.FALLBACK, api_key="sk-another-test-key-000"),
                        workers=[self.G1, dict(self.G2, password="another-worker-pass")],
                        telegram_bot_token="123456789:" + "B" * 35, telegram_chat_id=-100123)
            self._calls(self.app, 1)
        text = "\n".join(logs.output)
        self.assertIn("changed fallback.api_key, telegram_bot_token, telegram_chat_id, workers[2].password", text)
        for secret in ("sk-another-test-key-000", "another-worker-pass", "B" * 35):
            self.assertNotIn(secret, text)
        # Applied hot: the next call to G2 carries the new password, the alerts have their Telegram sender.
        self.assertEqual(self.app.blueprints["router"].live.workers[4].password, "another-worker-pass")
        self.assertIsNotNone(self.app.blueprints["router"].alerts.send)

    def test_default_model_is_applied_to_the_next_call(self):
        self._calls(self.app, 1)
        self._write(default_model="gemini-4-hydrogen-medium")
        self._calls(self.app, 1)
        self.assertEqual([b["model"] for b in self.bodies], ["Gemini 4 Hydrogen (High)", "gemini-4-hydrogen-medium"])

    def test_background_poll_looks_at_the_config_and_leaves_a_switched_off_worker_alone(self):
        """No request arrives: the poll cycle itself sees the switch, does not poll the worker and forgets that it
        was offline."""
        poller = self.app.blueprints["router"].worker_poller
        self.offline.add("g1.example.com")
        with patch("router.poll_worker_limits", side_effect=self._status):
            for _ in range(3):
                poller.run_cycle()
            self.assertEqual([w["host"] for w in poller.snapshot()["workers_offline"]], ["g1.example.com"])
            self._write(workers=[dict(self.G1, enabled=False), self.G2])
            del self.polled[:]
            poller.run_cycle()
        self.assertEqual(sorted(self.polled), ["g2.example.com", "local", "local-claude", "local-codex"])
        self.assertEqual(poller.snapshot()["workers_offline"], [])
        self.assertEqual(poller.snapshot()["workers_total"], 4)


class TestHotSwitchKeepsState(_HotSwitchHarness, unittest.TestCase):
    """What is known about a worker's quota is not lost by switching it off and on."""

    EXHAUSTED = '{"error": "RESOURCE_EXHAUSTED: You have hit your usage limit. Resets in 2h."}'

    def test_router_keeps_a_worker_out_until_its_reset_across_a_switch(self):
        self.refusing = {"local-codex": (429, self.EXHAUSTED)}
        self.assertEqual(self._calls(self.app, 2), ["L", "K"])  # Codex refused and is out for two hours
        self.refusing = {}
        until = self._health()["workers_exhausted"][0]["until"]
        self._write(codex=dict(self.CODEX, enabled=False))
        self._calls(self.app, 4)
        self.assertEqual(self._health()["workers_exhausted"], [])  # a switched-off worker is not reported
        self._write(codex=self.CODEX)
        self.now += 3600
        self.assertNotIn("C", self._calls(self.app, 8))
        self.assertEqual([(w["host"], w["until"]) for w in self._health()["workers_exhausted"]], [("local-codex", until)])
        self.now += 3601  # the reset has passed
        self.assertEqual(Counter(self._calls(self.app, 5)), {x: 1 for x in self.RING})

    def test_claude_limits_survive_a_switch_in_memory_and_on_disk(self):
        info = _rate_limit_info(five_hour=0.75, five_hour_reset=int(time.time()) + 3600,
                                seven_day_reset=int(time.time()) + 7200)
        self.claude_trackers[0].record(info)
        before = self.client.get("/claude/limits", headers=self.AUTH).get_json()
        self.assertEqual(before["groups"]["claude"]["five_hour_remaining"], 0.25)
        self._write(claude=dict(self.CLAUDE, enabled=False))
        self.assertEqual(self.client.get("/claude/limits", headers=self.AUTH).status_code, 503)
        self._write(claude=self.CLAUDE)
        self.assertEqual(self.client.get("/claude/limits", headers=self.AUTH).get_json(), before)
        self.assertEqual(len(self.claude_trackers), 1)  # the same tracker, not a new one
        with open(os.path.join(self.dir, "claude_limits.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["windows"]["five_hour"]["utilization"], 0.75)

    def test_limits_threads_stop_while_off_and_keep_their_tracker(self):
        for mock, change_off, change_on in (
            (self.mock_LimitsTracker, {"agy": {"enabled": False}}, {"agy": {"enabled": True}}),
            (self.mock_CodexLimitsTracker, {"codex": dict(self.CODEX, enabled=False)}, {"codex": self.CODEX}),
        ):
            tracker = mock.return_value
            started = tracker.start.call_count
            self.assertEqual((mock.call_count, tracker.stop.call_count), (1, 0))
            self._write(**change_off)
            self._health()
            self._write(default_model="another reload while it is off")
            self._health()
            tracker.stop.assert_called_once_with(wait=False)
            self.assertEqual(tracker.start.call_count, started)
            self._write(**change_on)
            self._health()
            self.assertEqual((mock.call_count, tracker.stop.call_count), (1, 1))  # the same tracker, started again
            self.assertEqual(tracker.start.call_count, started + 1)


class TestHotSwitchLocalBackends(_HotSwitchHarness, unittest.TestCase):
    """The worker side: the endpoints of a switched-off backend answer 503, its settings are applied hot."""

    def _chat(self, prefix):
        return self.client.post(f"{prefix}/chat", json={"prompt": "hi", "model": "m"}, headers=self.AUTH)

    def test_endpoints_of_a_switched_off_backend_answer_503_and_run_nothing(self):
        for prefix, section, off, on in (
            ("", "agy", {"agy": {"enabled": False}}, {"agy": {"enabled": True}}),
            ("/codex", "codex", {"codex": dict(self.CODEX, enabled=False)}, {"codex": self.CODEX}),
            ("/claude", "claude", {"claude": dict(self.CLAUDE, enabled=False)}, {"claude": self.CLAUDE}),
        ):
            self.assertEqual(self._chat(prefix).status_code, 200)
            ran = len(self.executed)
            self._write(**off)
            for res in (self._chat(prefix), self.client.get(f"{prefix}/limits", headers=self.AUTH)):
                self.assertEqual(res.status_code, 503)
                self.assertEqual(res.get_json(), {
                    "error": f"The {section} backend is switched off by config ({section}.enabled)",
                    "switched_off": True})
            self.assertEqual(len(self.executed), ran)
            # Still behind the node's password.
            self.assertEqual(self.client.post(f"{prefix}/chat", json={"prompt": "hi"}).status_code, 401)
            self._write(**on)
            self.assertEqual(self._chat(prefix).status_code, 200)
            self.assertEqual(self.client.get(f"{prefix}/limits", headers=self.AUTH).status_code, 200)
            self.assertEqual(len(self.executed), ran + 1)

    def test_backend_settings_are_applied_to_the_next_run(self):
        self._chat("/codex")
        self._chat("/claude")
        self._write(codex=dict(self.CODEX, model="gpt-6-terra", reasoning_effort="low", timeout=120),
                    claude=dict(self.CLAUDE, model="claude-fable-5-2", effort="high", timeout=90))
        self._chat("/codex")
        self._chat("/claude")
        codex = [(s.model, s.reasoning_effort, s.timeout) for b, s in self.executed if b == "codex"]
        claude = [(s.model, s.effort, s.timeout) for b, s in self.executed if b == "claude"]
        self.assertEqual(codex, [("gpt-6-luna", "high", 600), ("gpt-6-terra", "low", 120)])
        self.assertEqual(claude, [("claude-haiku-5-5", "low", 600), ("claude-fable-5-2", "high", 90)])


class TestHotSwitchWorkerOnlyNode(_HotSwitchHarness, unittest.TestCase):
    """A worker-only node with agy alone: a backend whose section is added to config.yaml later comes up hot."""

    IS_ROUTER = False

    def _config(self):
        return {"is_worker": True, "is_router": False, "port": 8799, "user": "admin", "password": "adminpass",
                "agy": {"enabled": True}}

    def test_section_added_and_removed_without_restart(self):
        self.assertEqual(self._health(), {"status": "ok", "is_worker": True, "is_router": False,
                                          "components": [{"name": "local", "enabled": True}]})
        self.assertEqual(self.client.get("/codex/limits", headers=self.AUTH).status_code, 503)
        with self.assertLogs("llm-router", level="INFO") as logs:
            self._write(codex=self.CODEX)
            res = self.client.post("/codex/chat", json={"prompt": "hi"}, headers=self.AUTH)
            self.assertEqual((res.status_code, res.get_json()["response"]), (200, "codex"))
            self._write(codex=None, agy={"enabled": False})
            self.assertEqual(self.client.post("/codex/chat", json={"prompt": "hi"}, headers=self.AUTH).status_code, 503)
            self.assertEqual(self.client.post("/chat", json={"prompt": "hi", "model": "m"},
                                              headers=self.AUTH).status_code, 503)
        self.assertEqual(self._switch_lines(logs, "local-codex"),
                         ["Component local-codex added by config, switched on",
                          "Component local-codex removed by config"])
        self.assertEqual(self._switch_lines(logs, "local"), ["Component local switched off by config"])
        self.assertEqual(self._health()["components"], [{"name": "local", "enabled": False, "state": "off by config"}])


class TestHealthComponents(_HotSwitchHarness, unittest.TestCase):
    """One `curl /health` shows every switch, and nothing secret."""

    def test_health_lists_every_component_with_its_switch(self):
        self.assertEqual(self._health()["components"], [
            {"name": "local", "enabled": True}, {"name": "local-codex", "enabled": True},
            {"name": "local-claude", "enabled": True}, {"name": "g1.example.com", "enabled": True},
            {"name": "g2.example.com", "enabled": True}, {"name": "fallback", "enabled": True},
        ])
        self._write(codex=dict(self.CODEX, enabled=False), workers=[self.G1, dict(self.G2, enabled=False)],
                    fallback=dict(self.FALLBACK, enabled=False), telegram_bot_token="123456789:" + "B" * 35,
                    telegram_chat_id=-100123)
        res = self.client.get("/health")  # public: no password
        off = {"enabled": False, "state": "off by config"}
        self.assertEqual(res.get_json()["components"], [
            {"name": "local", "enabled": True}, dict(off, name="local-codex"),
            {"name": "local-claude", "enabled": True}, {"name": "g1.example.com", "enabled": True},
            dict(off, name="g2.example.com"), dict(off, name="fallback"),
        ])
        self.assertEqual(res.get_json()["workers_total"], 3)
        for secret in ("adminpass", "sk-test-not-a-real-key", "B" * 35, "-100123", '"p"'):
            self.assertNotIn(secret, res.get_data(as_text=True))

    def test_cooldown_of_a_switched_off_worker_does_not_degrade_health(self):
        self.refusing = {"local-codex": (502, _RefusalHarness.ELIGIBILITY)}
        self._calls(self.app, 2)
        self.assertEqual(self._health()["status"], "degraded")
        self._write(codex=dict(self.CODEX, enabled=False))
        health = self._health()
        self.assertEqual((health["status"], health["workers_in_cooldown"]), ("ok", []))
        self._write(codex=self.CODEX)
        self.assertEqual([w["host"] for w in self._health()["workers_in_cooldown"]], ["local-codex"])


class TestTrackerRestart(unittest.TestCase):
    """A limits thread told to stop while it is in a read does not swallow the start that follows (a backend
    switched off and on again within one read)."""

    def _check(self, tracker):
        in_fetch, release, fetched = threading.Event(), threading.Event(), []

        def fetch():
            fetched.append(threading.current_thread())
            in_fetch.set()
            release.wait(5)

        tracker.fetch_current_limits = fetch
        tracker.start()
        self.assertTrue(in_fetch.wait(5))
        first = fetched[0]
        started = time.monotonic()
        tracker.stop(wait=False)
        self.assertLess(time.monotonic() - started, 1.0)  # the reload does not wait for the read
        in_fetch.clear()
        tracker.start()
        self.assertTrue(in_fetch.wait(5))  # the new thread reads at once (Codex) or after its interval (agy)
        release.set()
        first.join(5)
        self.assertFalse(first.is_alive())
        self.assertIsNot(fetched[-1], first)
        self.assertTrue(fetched[-1].is_alive())
        tracker.stop()
        self.assertFalse(fetched[-1].is_alive())

    def test_agy_limits_thread_starts_again_after_a_stop_without_waiting(self):
        with tempfile.TemporaryDirectory() as d:
            tracker = LimitsTracker(agy_binary="/usr/bin/agy", interval_seconds=0.01,
                                    storage_path=os.path.join(d, "limits.json"))
            self._check(tracker)

    def test_codex_limits_thread_starts_again_after_a_stop_without_waiting(self):
        from codex_limits import CodexLimitsTracker
        with tempfile.TemporaryDirectory() as d:
            tracker = CodexLimitsTracker(codex_binary="/usr/bin/codex", interval_seconds=0.01,
                                         storage_path=os.path.join(d, "codex_limits.json"))
            self._check(tracker)




# ----------------------------------------------------------------------------------------------------------------
# Reset probe: a Claude worker that is out for its quota gets one ordinary request per interval, so a limit reset
# before its recorded time is noticed without a file edit or a restart.
# ----------------------------------------------------------------------------------------------------------------

from router import RESET_PROBE_INTERVAL_SECONDS, ResetProbe  # noqa: E402


class _ResetProbeHarness(_RotationHarness):
    """The rotation harness with one clock for the cooldown and the probe, and a Claude worker K whose refusal is
    the usage-limit answer of /claude/chat."""

    WEEK = 100_000
    LIMIT = (429, json.dumps({"error": f"RESOURCE_EXHAUSTED: claude usage limit reached: limit. Resets in {WEEK}s.",
                              "details": {"returncode": 1, "error": "limit"}}))

    def _app(self, **kw):
        app = super()._app(**kw)
        app.blueprints["router"].reset_probe.clock = lambda: self.now
        return app

    def _exhaust(self):
        """K's tracker says the weekly window is used up and K refuses every call."""
        self.weekly = {"local-claude": 0.0}
        self.refusing["local-claude"] = self.LIMIT

    def _recover(self):
        """The limit was reset on Anthropic's side: K answers, and its tracker learns it only from a run."""
        del self.refusing["local-claude"]
        self.recovered = True

    def _status(self, w, timeout=4.0):
        ws = super()._status(w, timeout)
        if w.backend == "claude":
            ws.claude_weekly = getattr(self, "weekly", {}).get(w.name, 1.0)
        return ws

    def _post(self, url, **kwargs):
        m = super()._post(url, **kwargs)
        if self.by_url[url] == "local-claude" and m.status_code == 200 and getattr(self, "recovered", False):
            self.weekly["local-claude"] = 0.96  # the answered run taught the tracker
        return m


class TestResetProbe(_ResetProbeHarness, unittest.TestCase):
    def test_probe_is_sent_once_per_interval_while_the_window_is_exhausted(self):
        app = self._app()
        self._exhaust()
        self.assertEqual(self._calls(app, 5), ["L", "C", "G1", "G2", "L"])
        self.assertNotIn("K", self.posted)  # the interval runs from the first sight of the exhaustion
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self.posted.clear()
        # The first request probes K, is refused and goes on to the ring's next worker; the others skip K.
        self.assertEqual(self._calls(app, 3), ["C", "G1", "G2"])
        self.assertEqual(self.posted, ["K", "C", "G1", "G2"])
        self.now += RESET_PROBE_INTERVAL_SECONDS - 1
        self.posted.clear()
        self._calls(app, 2)
        self.assertNotIn("K", self.posted)
        self.now += 1
        self._calls(app, 2)
        self.assertEqual(self.posted.count("K"), 1)

    def test_answered_probe_restores_the_worker_at_once(self):
        app = self._app()
        self._exhaust()
        self._calls(app, 1)
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self._recover()
        with self.assertLogs("llm-router.router", level="INFO") as logs:
            # The probe is the answer of the first request; K then takes its turns in the ring as before.
            self.assertEqual(self._calls(app, 6), ["K", "C", "K", "G1", "G2", "L"])
        self.assertEqual(sum("answered the probe" in line for line in logs.output), 1)
        self.assertEqual(sum("a probe for an early quota reset" in line for line in logs.output), 1)

    def test_refused_probe_spends_no_attempt_and_changes_no_record(self):
        # Mode off: one attempt per call. The refused probe must leave it to the picked worker, not to the paid API.
        app = self._app(rotation=False)
        self._exhaust()
        self._calls(app, 1)
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self.posted.clear()
        with self.assertLogs("llm-router.router", level="INFO") as logs:
            routed = self._calls(app, 1)
        self.assertEqual(self.posted[0], "K")
        self.assertEqual(len(self.posted), 2)
        self.assertNotEqual(routed, ["F"])
        self.assertEqual(sum("refused the probe" in line for line in logs.output), 1)
        health = app.test_client().get("/health").get_json()
        self.assertEqual(health["workers_exhausted"], [])
        self.assertEqual(health["workers_in_cooldown"], [])
        # Inside the interval the next requests skip K.
        self.posted.clear()
        self._calls(app, 3)
        self.assertNotIn("K", self.posted)

    def test_refused_probe_with_no_other_worker_goes_to_the_fallback_as_without_it(self):
        app = self._app()
        self._only("local-claude")
        self._exhaust()
        self.assertEqual(self._calls(app, 1), ["F"])
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self.posted.clear()
        self.assertEqual(self._calls(app, 2), ["F", "F"])
        self.assertEqual(self.posted, ["K"])

    def test_probe_of_a_worker_out_until_the_reset_keeps_the_recorded_reset(self):
        # K's own numbers show quota, but it refused with the usage limit: the router holds it out until the reset.
        app = self._app()
        self.refusing["local-claude"] = self.LIMIT
        self.assertEqual(self._calls(app, 3), ["L", "C", "G1"])  # K refused in its turn, G1 retried
        client = app.test_client()
        before = client.get("/health").get_json()["workers_exhausted"]
        self.assertEqual([c["host"] for c in before], ["local-claude"])
        self.posted.clear()
        self._calls(app, 2)
        self.assertNotIn("K", self.posted)
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self._calls(app, 3)
        self.assertEqual(self.posted.count("K"), 1)
        # The refused probe neither moved the reset nor added a cooldown.
        health = client.get("/health").get_json()
        self.assertEqual(health["workers_exhausted"], before)
        self.assertEqual(health["workers_in_cooldown"], [])
        # An answered probe clears the record.
        self.now += RESET_PROBE_INTERVAL_SECONDS
        del self.refusing["local-claude"]
        self.posted.clear()
        self._calls(app, 1)
        self.assertEqual(self.posted, ["K"])
        self.assertEqual(client.get("/health").get_json()["workers_exhausted"], [])

    def test_recorded_reset_time_restores_the_worker_without_a_probe(self):
        app = self._app()
        self.refusing["local-claude"] = self.LIMIT
        self._calls(app, 3)
        del self.refusing["local-claude"]
        self.now += self.WEEK
        with self.assertLogs("llm-router.router", level="INFO") as logs:
            self.assertIn("K", self._calls(app, 5))
        self.assertFalse(any("probe" in line for line in logs.output))

    def test_other_backends_are_not_probed(self):
        app = self._app()
        self.quota["local-codex"] = 0.0
        self.quota["g1.example.com"] = 0.0
        self._calls(app, 1)
        self.now += RESET_PROBE_INTERVAL_SECONDS
        self.posted.clear()
        self._calls(app, 4)
        self.assertNotIn("C", self.posted)
        self.assertNotIn("G1", self.posted)

    def test_agy_worker_out_until_a_far_reset_with_quota_left_is_probed_hourly(self):
        # 23.12.2026, llm93: "Individual quota reached ... Resets in 145h" while its /limits showed 100 %.
        from router import STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS
        app = self._app()
        self.refusing["g1.example.com"] = (429, "Individual quota reached. Resets in 145h")
        self._calls(app, 4)
        client = app.test_client()
        self.assertEqual([c["host"] for c in client.get("/health").get_json()["workers_exhausted"]],
                         ["g1.example.com"])
        self._calls(app, 1)  # the first sight of the exhaustion starts the interval
        self.now += STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS - 1
        self.posted.clear()
        self._calls(app, 4)
        self.assertNotIn("G1", self.posted)
        self.now += 1
        self.posted.clear()
        self._calls(app, 4)
        self.assertEqual(self.posted.count("G1"), 1)  # one refused probe, the record unchanged
        self.assertEqual(len(client.get("/health").get_json()["workers_exhausted"]), 1)
        self.now += STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS
        del self.refusing["g1.example.com"]
        self.posted.clear()
        self._calls(app, 1)
        self.assertEqual(self.posted, ["G1"])
        self.assertEqual(client.get("/health").get_json()["workers_exhausted"], [])

    def test_agy_worker_out_until_the_reset_whose_limits_agree_is_not_probed(self):
        from router import STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS
        app = self._app()
        self.refusing["g1.example.com"] = (429, "Individual quota reached. Resets in 145h")
        self._calls(app, 4)
        self.quota["g1.example.com"] = 0.0
        self.now += STALE_EXHAUSTION_PROBE_INTERVAL_SECONDS
        self.posted.clear()
        self._calls(app, 4)
        self.assertNotIn("G1", self.posted)

    def test_concurrent_requests_send_one_probe(self):
        probe = ResetProbe(clock=lambda: self.now)
        self.assertFalse(probe.due("k"))
        self.now += RESET_PROBE_INTERVAL_SECONDS
        results = []
        threads = [threading.Thread(target=lambda: results.append(probe.due("k"))) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results.count(True), 1)
        probe.forget("k")
        self.assertFalse(probe.due("k"))


class TestClaudeRunAnswered(unittest.TestCase):
    """An answered run proves no window refuses: a stale `rejected` record does not outlive it."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="llm-router-test-claude-")
        self.path = os.path.join(self.dir, "claude_limits.json")
        self.tracker = ClaudeLimitsTracker(storage_path=self.path, clock=lambda: float(CLAUDE_NOW))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_answered_run_whose_event_lacks_the_rejected_window_restores_it(self):
        self.tracker.record(_rate_limit_info(seven_day=1.0, seven_day_status="rejected"))
        self.assertEqual(self.tracker.claude_group()["weekly_remaining"], 0.0)
        app = Flask(__name__)
        app.register_blueprint(create_claude_blueprint(self.tracker, _claude_cfg(timeout=300)))
        five_hour_only = {"status": "allowed", "rateLimitType": "five_hour", "utilization": 0.2,
                          "resetsAt": CLAUDE_5H_RESET}
        with patch("claude_executor.subprocess.run",
                   return_value=_proc(_claude_stdout(rate_limits=[five_hour_only]), stderr="")):
            res = app.test_client().post("/claude/chat", json={"prompt": "ping"})
        self.assertEqual(res.status_code, 200)
        group = self.tracker.claude_group()
        self.assertFalse(group["limit_reached"])
        self.assertEqual(group["weekly_remaining"], 1.0)
        self.assertEqual(group["five_hour_remaining"], 0.8)
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(list(json.load(f)["windows"]), ["five_hour"])

    def test_answered_run_keeps_windows_that_are_not_rejected(self):
        self.tracker.record(_rate_limit_info())
        before = self.tracker.get_limits()
        self.tracker.run_answered()
        self.assertEqual(self.tracker.get_limits(), before)


class TestClaudeLimitsConcurrentWrites(unittest.TestCase):
    def test_concurrent_records_write_the_file_without_errors(self):
        directory = tempfile.mkdtemp(prefix="llm-router-test-claude-")
        self.addCleanup(__import__("shutil").rmtree, directory, True)
        path = os.path.join(directory, "claude_limits.json")
        tracker = ClaudeLimitsTracker(storage_path=path, clock=lambda: float(CLAUDE_NOW))
        start = threading.Barrier(8)

        def run(index):
            start.wait()
            for step in range(40):
                tracker.record(_rate_limit_info(five_hour=(index * 40 + step) / 1000))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
        with patch("claude_limits.logger.error") as error:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(error.call_args_list, [])
        # The file is the last change, whole, and no temp file is left.
        with open(path, encoding="utf-8") as f:
            on_disk = json.load(f)
        self.assertEqual(on_disk["windows"]["five_hour"]["utilization"],
                         tracker.claude_group()["five_hour_utilization"])
        self.assertEqual(os.listdir(directory), ["claude_limits.json"])


if __name__ == "__main__":
    unittest.main()
