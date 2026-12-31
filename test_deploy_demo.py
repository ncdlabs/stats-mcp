import importlib.util, io, json, os, unittest
from unittest.mock import patch

import server
spec = importlib.util.spec_from_file_location(
    "deploy_demo", os.path.join(os.path.dirname(__file__), "scripts", "deploy_demo.py"))
dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)

class DeployDemoTest(unittest.TestCase):
    def test_cm_name(self):
        self.assertEqual(dd.cm_name("5ac6d2e040f804af"), "stats-demo-code-5ac6d2e040f8")
    def test_runtime_files_exclude_tests_include_server(self):
        files = dd.runtime_files()
        self.assertIn("server.py", files)
        self.assertIn("batch.py", files)
        self.assertFalse([f for f in files if f.startswith("test_")])
    def test_kubeconfig_flow_style_parse(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("clusters: [{name: k3s, cluster: {server: https://k3s.example:6443, "
                    "}}]\n"
                    "users: [{name: d, user: {token: abc123}}]\n")
            path = f.name
        k = dd.K8s(path)
        self.assertEqual(k.server, "https://k3s.example:6443")
        self.assertEqual(k.token, "abc123")
    def test_discovery_contract_profiles(self):
        self.assertEqual(dd.discovery_contract(server, {}),
                         ("canonical", frozenset(server.CANONICAL_TOOLS)))
        self.assertEqual(dd.discovery_contract(server, {"STATS_MCP_DISCOVERY_PROFILE": " LEGACY "}),
                         ("legacy", frozenset(server.LEGACY_TOOLS)))
        with self.assertRaises(server.ConfigError):
            dd.discovery_contract(server, {"STATS_MCP_DISCOVERY_PROFILE": "invalid"})

    def _smoke(self, profile, *, names=None, version=None, calculation_error=False, rpc_error=False, raw_result=269 / 425 * 100):
        expected = dd.discovery_contract(server, {"STATS_MCP_DISCOVERY_PROFILE": profile})[1]
        requests = []
        def respond(req, timeout):
            request = json.loads(req.data)
            requests.append(request)
            if request["method"] == "initialize":
                result = {"serverInfo": {"version": version or server.VERSION}}
            elif request["method"] == "tools/list":
                result = {"tools": [{"name": name} for name in
                                    (sorted(expected) if names is None else names)]}
            else:
                args = request["params"]["arguments"]
                assert args["expression"] == "269/425*100"
                assert args["digits"] == 1
                result = {"structuredContent": {"result": raw_result, "formatted": "63.3"},
                          "isError": calculation_error}
            response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
            if rpc_error and request["method"] == "tools/list":
                response = {"jsonrpc": "2.0", "id": request["id"],
                            "error": {"code": -32603, "message": "failure"}}
            return io.BytesIO(json.dumps(response).encode())
        with patch.object(dd.urllib.request, "urlopen", side_effect=respond):
            dd.smoke("http://fixture.invalid", server.VERSION, expected)
        return requests

    def test_smoke_canonical_and_legacy_profiles(self):
        calls = self._smoke("canonical")
        self.assertEqual([r["params"]["name"] for r in calls[2:]], ["math", "evaluate"])
        self.assertEqual(calls[2]["params"]["arguments"]["tool"], "evaluate")
        calls = self._smoke("legacy")
        self.assertEqual([r["params"]["name"] for r in calls[2:]], ["evaluate"])

    def test_smoke_rejects_same_count_wrong_names_and_duplicate_names(self):
        names = sorted(server.CANONICAL_TOOLS)
        for incorrect in (names[:-1] + ["unexpected"], names[:-1] + names[:1], names[:-1]):
            with self.subTest(incorrect=incorrect), self.assertRaisesRegex(SystemExit, "tools/list mismatch"):
                self._smoke("canonical", names=incorrect)

    def test_smoke_rejects_version_and_rpc_or_calculation_errors(self):
        with self.assertRaisesRegex(SystemExit, "version mismatch"):
            self._smoke("canonical", version="0.0.0")
        with self.assertRaisesRegex(SystemExit, "invalid smoke response"):
            self._smoke("canonical", rpc_error=True)
        with self.assertRaisesRegex(SystemExit, "calculation failed"):
            self._smoke("canonical", calculation_error=True)
        with self.assertRaisesRegex(SystemExit, "calculation failed"):
            self._smoke("canonical", raw_result=0)

    def test_patch_deploy_passes_exact_profile(self):
        from unittest.mock import Mock
        k = Mock()
        k.call.side_effect = [{}, {"metadata": {"generation": 1}, "spec": {"replicas": 1},
            "status": {"observedGeneration": 1, "updatedReplicas": 1, "readyReplicas": 1}}]
        dd.patch_deploy(k, "fixture", "configmap", "abc", "legacy")
        patch_body = k.call.call_args_list[0].args[2]
        env = patch_body["spec"]["template"]["spec"]["containers"][0]["env"]
        self.assertIn({"name": "STATS_MCP_DISCOVERY_PROFILE", "value": "legacy"}, env)

    def test_main_does_not_promote_when_staging_smoke_fails(self):
        from unittest.mock import Mock
        for profile in ("canonical", "legacy"):
            with self.subTest(profile=profile), patch.dict(os.environ, {
                    "KUBECONFIG": "fixture", "GITHUB_SHA": "abcdef123456", "STATS_MCP_DISCOVERY_PROFILE": profile}), \
                    patch.object(dd, "K8s", return_value=Mock()), \
                    patch.object(dd, "runtime_files", return_value=[]), \
                    patch.object(dd, "patch_deploy") as deploy, \
                    patch.object(dd, "smoke", side_effect=SystemExit("staging smoke failed")) as smoke:
                with self.assertRaisesRegex(SystemExit, "staging smoke failed"):
                    dd.main()
                self.assertEqual(deploy.call_count, 1)
                self.assertEqual(deploy.call_args.args[1], "stats-demo-staging")
                self.assertEqual(deploy.call_args.args[-1], profile)
                self.assertEqual(smoke.call_args.args[-1], dd.discovery_contract(server, os.environ)[1])

if __name__ == "__main__":
    unittest.main()
