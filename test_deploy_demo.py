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
if __name__ == "__main__":
    unittest.main()
