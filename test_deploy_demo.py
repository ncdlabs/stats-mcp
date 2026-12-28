import importlib.util, os, unittest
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
                    "certificate-authority-data: Q0E=}}]\n"
                    "users: [{name: d, user: {token: abc123}}]\n")
            path = f.name
        k = dd.K8s(path)
        self.assertEqual(k.server, "https://k3s.example:6443")
        self.assertEqual(k.token, "abc123")
if __name__ == "__main__":
    unittest.main()
