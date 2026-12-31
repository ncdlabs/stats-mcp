"""Server hardening tests: config validation, auth/bind defaults,
HTTP status codes, read deadline, concurrency bound, spawn worker,
and Dockerfile completeness."""
import ast
import json
import os
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

import server

HERE = os.path.dirname(os.path.abspath(__file__))


def make_config(**overrides):
    base = dict(host="127.0.0.1", port=0, tokens={},
                allow_unauthenticated=False, concurrency=2,
                http_concurrency=4, timeout_sec=10.0, memory_mb=512,
                read_timeout_sec=2.0)
    base.update(overrides)
    return server.Config(**base)


class ConfigTests(unittest.TestCase):
    def test_defaults_bind_loopback(self):
        config = server.load_config({})
        self.assertEqual(config.host, "127.0.0.1")
        server.validate_bind(config)  # loopback + open is allowed

    def test_non_loopback_without_auth_refused(self):
        config = server.load_config({"STATS_MCP_HOST": "0.0.0.0"})
        with self.assertRaises(server.ConfigError) as ctx:
            server.validate_bind(config)
        self.assertIn("without authentication", str(ctx.exception))

    def test_non_loopback_with_token_or_explicit_optout(self):
        server.validate_bind(server.load_config(
            {"STATS_MCP_HOST": "0.0.0.0", "STATS_MCP_TOKEN": "s3cret"}))
        server.validate_bind(server.load_config(
            {"STATS_MCP_HOST": "0.0.0.0",
             "STATS_MCP_ALLOW_UNAUTHENTICATED": "1"}))

    def test_bad_concurrency_fails_cleanly(self):
        for raw in ("banana", "0", "-1", "65", "1.5"):
            with self.assertRaises(server.ConfigError) as ctx:
                server.load_config({"STATS_MCP_CONCURRENCY": raw})
            self.assertIn("STATS_MCP_CONCURRENCY", str(ctx.exception))

    def test_bad_numeric_and_bool_config(self):
        for env in ({"PORT": "99999"}, {"PORT": "http"},
                    {"STATS_MCP_TIMEOUT_SEC": "0"},
                    {"STATS_MCP_TIMEOUT_SEC": "nan"},
                    {"STATS_MCP_MEMORY_MB": "1"},
                    {"STATS_MCP_HTTP_CONCURRENCY": "0"},
                    {"STATS_MCP_READ_TIMEOUT_SEC": "-5"},
                    {"STATS_MCP_ALLOW_UNAUTHENTICATED": "maybe"}):
            with self.assertRaises(server.ConfigError, msg=str(env)):
                server.load_config(env)

    def test_tokens_file_validation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.json")
            with open(path, "w") as fh:
                fh.write("{not json")
            with self.assertRaises(server.ConfigError):
                server.load_config({"STATS_MCP_TOKENS_FILE": path})
            with open(path, "w") as fh:
                json.dump({"alice": {"token": ""}}, fh)
            with self.assertRaises(server.ConfigError):
                server.load_config({"STATS_MCP_TOKENS_FILE": path})
            with open(path, "w") as fh:
                json.dump({"alice": {"token": "abc"}}, fh)
            config = server.load_config({"STATS_MCP_TOKENS_FILE": path})
            self.assertEqual(config.tokens, {"alice": "abc"})
        with self.assertRaises(server.ConfigError):
            server.load_config(
                {"STATS_MCP_TOKENS_FILE": "/nonexistent/tokens.json"})

    def test_main_bad_config_exit_code(self):
        old = os.environ.get("STATS_MCP_CONCURRENCY")
        os.environ["STATS_MCP_CONCURRENCY"] = "banana"
        try:
            self.assertEqual(server.main([]), 2)
        finally:
            if old is None:
                del os.environ["STATS_MCP_CONCURRENCY"]
            else:
                os.environ["STATS_MCP_CONCURRENCY"] = old


class WorkerTests(unittest.TestCase):
    def test_spawn_worker_evaluates(self):
        result = server.call_tool(
            "evaluate", {"expression": "269/425*100", "digits": 1},
            config=make_config())
        self.assertEqual(result["formatted"], "63.3")

    def test_bad_tool_and_args_are_client_errors(self):
        with self.assertRaises(server.core.StatsError):
            server.call_tool("nope", {}, config=make_config())
        with self.assertRaises(server.core.StatsError):
            server.call_tool("evaluate", ["not", "a", "dict"],
                             config=make_config())
        with self.assertRaises(server.core.StatsError):
            server.call_tool("evaluate", {"expression": "1/0"},
                             config=make_config())


class RpcTests(unittest.TestCase):
    def test_unexpected_tool_exception_is_rpc_error_not_tool_success(self):
        # An unexpected server/runtime fault must not be masked as a tool result.
        original = server.call_tool
        def boom(*_a, **_k):
            raise RuntimeError("boom")
        server.call_tool = boom
        try:
            code, obj = server.handle_rpc(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "evaluate", "arguments": {"expression": "1+1"}}},
                config=make_config())
        finally:
            server.call_tool = original
        self.assertEqual(code, 500)
        self.assertEqual(obj["error"]["code"], -32603)
        self.assertIn("internal error", obj["error"]["message"])
        self.assertNotIn("boom", obj["error"]["message"])
        self.assertNotIn("result", obj)

    def test_new_statistical_tools_are_registered_with_schemas(self):
        self.assertIn("power_analysis", server.TOOLS)
        self.assertIn("survival", server.TOOLS)
        self.assertIn("multiple_testing", server.TOOLS)
        self.assertIn("uncertainty", server.TOOLS)
        self.assertIn("multivariate_logistic_regression", server.TOOLS)
        self.assertIn("agreement", server.TOOLS)
        self.assertIn("meta_analysis", server.TOOLS)
        self.assertIn("diagnostic", server.TOOLS)
        self.assertIn("count_regression", server.TOOLS)
        self.assertIn("p_values", server.SCHEMAS["multiple_testing"]["required"])
        self.assertIn("target_power", server.SCHEMAS["power_analysis"]["properties"])
        self.assertIn("times", server.SCHEMAS["survival"]["required"])
        self.assertIn("events", server.SCHEMAS["survival"]["required"])

    def test_invalid_rpc_is_400_not_500(self):
        for body in ([], {"method": 3}, {"method": "tools/call",
                                          "params": []},
                     {"method": "tools/call", "params": {"name": 3}},
                     {"method": "tools/call",
                      "params": {"name": "evaluate",
                                 "arguments": [1]}}):
            code, obj = server.handle_rpc(body, config=make_config())
            self.assertEqual(code, 400, body)
            self.assertIn("error", obj)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(tokens={"alice": "s3cret"})
        self.httpd = server.make_server(self.config)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None, method="POST",
                raw=None):
        data = raw if raw is not None else (
            json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            method=method,
            headers={"Content-Type": "application/json",
                     **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def auth(self):
        return {"Authorization": "Bearer s3cret"}

    def test_healthz_open_and_auth_required_for_tools(self):
        code, obj = self.request("/healthz", method="GET")
        self.assertEqual(code, 200)
        self.assertTrue(obj["auth"])
        code, _ = self.request("/v1/tools/evaluate",
                               {"expression": "1+1"})
        self.assertEqual(code, 401)
        code, obj = self.request("/v1/tools/evaluate",
                                 {"expression": "1+1"},
                                 headers=self.auth())
        self.assertEqual(code, 200)

    def test_invalid_requests_are_4xx_not_500(self):
        cases = [
            ("/v1/tools/evaluate", b"{not json", 400),
            ("/v1/tools/evaluate", b"[1,2]", 400),
            ("/v1/tools/evaluate", b'{"expression": "1/0"}', 400),
            ("/v1/tools/nope", b"{}", 404),
            ("/nope", b"{}", 404),
        ]
        for path, raw, expected in cases:
            code, obj = self.request(path, raw=raw, headers=self.auth())
            self.assertEqual(code, expected, (path, raw, obj))
            self.assertIn("error", obj)

    def test_rpc_invalid_params_400(self):
        code, obj = self.request(
            "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                     "params": {"name": 3}}, headers=self.auth())
        self.assertEqual(code, 400)

    def raw_request(self, payload):
        with socket.create_connection(("127.0.0.1", self.port),
                                      timeout=10) as sock:
            sock.sendall(payload)
            chunks = []
            while True:
                try:
                    chunk = sock.recv(65536)
                except ConnectionError:
                    # Windows may raise ConnectionAbortedError (WinError
                    # 10053) when the server closes after sending a response.
                    break
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks)

    def test_bad_content_length_400_and_missing_411(self):
        resp = self.raw_request(
            b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n"
            b"Authorization: Bearer s3cret\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: banana\r\n\r\n{}")
        self.assertIn(b" 400 ", resp.split(b"\r\n", 1)[0])
        resp = self.raw_request(
            b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n"
            b"Authorization: Bearer s3cret\r\n"
            b"Content-Type: application/json\r\n\r\n")
        self.assertIn(b" 411 ", resp.split(b"\r\n", 1)[0])

    def test_read_deadline(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.config = make_config(tokens={"alice": "s3cret"},
                                  read_timeout_sec=0.3)
        self.httpd = server.make_server(self.config)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        start = time.monotonic()
        resp = self.raw_request(
            b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n"
            b"Authorization: Bearer s3cret\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 100\r\n\r\n{\"expression\":")
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 5)
        self.assertIn(b" 408 ", resp.split(b"\r\n", 1)[0])

    def test_http_concurrency_bound_503(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.config = make_config(tokens={"alice": "s3cret"},
                                  http_concurrency=1)
        self.httpd = server.make_server(self.config)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        entered, release = threading.Event(), threading.Event()
        original = server.call_tool

        def slow_tool(name, args, config=None):
            entered.set()
            release.wait(10)
            return {"ok": True}

        server.call_tool = slow_tool
        results = {}
        try:
            first = threading.Thread(
                target=lambda: results.__setitem__(
                    "first", self.request("/v1/tools/evaluate",
                                          {"expression": "1+1"},
                                          headers=self.auth())),
                daemon=True)
            first.start()
            self.assertTrue(entered.wait(10))
            busy_body = b'{"expression":"1+1"}'
            resp = self.raw_request(
                b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n"
                b"Authorization: Bearer s3cret\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(busy_body)).encode() +
                b"\r\n\r\n" + busy_body)
            self.assertIn(b" 503 ", resp.split(b"\r\n", 1)[0])

            # A client that stops midway through a body still receives the
            # overload response promptly; body draining must be bounded.
            with socket.create_connection(("127.0.0.1", self.port),
                                          timeout=1) as slow_body:
                slow_body.settimeout(1)
                slow_body.sendall(
                    b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n"
                    b"Authorization: Bearer s3cret\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 100\r\n\r\n{")
                partial_response = slow_body.recv(4096)
            self.assertIn(b" 503 ", partial_response.split(b"\r\n", 1)[0])

            # Incomplete headers are bounded by the short overload-header
            # timeout and do not occupy a thread for the normal body timeout.
            slow_header_start = time.monotonic()
            with socket.create_connection(("127.0.0.1", self.port),
                                          timeout=1) as slow_header:
                slow_header.settimeout(1)
                slow_header.sendall(
                    b"POST /v1/tools/evaluate HTTP/1.1\r\nHost: x\r\n")
                self.assertEqual(slow_header.recv(4096), b"")
            self.assertLess(time.monotonic() - slow_header_start, 1)
            release.set()
            first.join(10)
            self.assertEqual(results["first"][0], 200)
        finally:
            release.set()
            server.call_tool = original


class DockerfileTests(unittest.TestCase):
    def test_image_contains_every_imported_local_module(self):
        with open(os.path.join(HERE, "server.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        local = {f[:-3] for f in os.listdir(HERE) if f.endswith(".py")}
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        needed = imported & local
        with open(os.path.join(HERE, "Dockerfile"), encoding="utf-8") as fh:
            dockerfile = fh.read()
        if "COPY *.py" not in dockerfile:
            for module in needed:
                self.assertIn(f"{module}.py", dockerfile)

    def test_image_removes_unused_vulnerable_setuptools(self):
        # Scanners flag setuptools 70.3.0 (CVE-2025-47273,
        # CVE-2026-59890, GHSA-xmj3-9gf7-h52w) from pip's vendored
        # SBOM; runtime is stdlib-only, so the Dockerfile must remove
        # pip (and ensurepip) as well and assert both are gone.
        with open(os.path.join(HERE, "Dockerfile"), encoding="utf-8") as fh:
            dockerfile = fh.read()
        self.assertIn("pip uninstall -y setuptools wheel pip", dockerfile)
        self.assertIn("ensurepip", dockerfile)
        self.assertIn("find_spec(m)", dockerfile)
        for name in os.listdir(HERE):
            if name.endswith(".py") and not name.startswith("test_"):
                with open(os.path.join(HERE, name), encoding="utf-8") as fh:
                    self.assertNotIn("setuptools", fh.read(), name)
                    self.assertNotIn("pkg_resources", fh.read(), name)


if __name__ == "__main__":
    unittest.main()
