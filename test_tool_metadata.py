"""Coverage and contract tests for model-facing tool descriptors."""

import inspect
import unittest

import server
from tool_metadata import TOOL_METADATA, build_schema, validate_metadata


class ToolMetadataTests(unittest.TestCase):
    def test_metadata_covers_exact_live_registry(self):
        planned = {"mixed_effects_regression", "unsupervised", "timeseries_model",
                   "time_analysis", "physical_science", "measurement",
                   "signal_analysis", "board_analysis", "math",
                   "association_analysis", "descriptive_statistics",
                   "inferential_statistics", "evidence_metrics"}
        self.assertEqual([], validate_metadata(set(server.TOOLS) | planned))

    def test_every_tool_builds_descriptive_input_schema(self):
        for name, (fn, _) in server.TOOLS.items():
            with self.subTest(tool=name):
                meta = TOOL_METADATA[name]
                schema = build_schema(fn, meta, name=name)
                self.assertEqual("object", schema["type"])
                self.assertEqual(schema["additionalProperties"], any(p.kind == p.VAR_KEYWORD for p in inspect.signature(fn).parameters.values()))
                self.assertIsInstance(schema["properties"], dict)
                self.assertTrue(schema["properties"])
                for prop_name, spec in schema["properties"].items():
                    self.assertIn("type", spec, f"{name}.{prop_name}")
                    self.assertTrue(spec.get("description"), f"{name}.{prop_name}")
                self.assertEqual(meta["output_schema"]["type"], "object")
                self.assertTrue(meta["usage"])
                self.assertTrue(meta["output"])
                self.assertTrue(meta["annotations"]["readOnlyHint"])
                self.assertFalse(meta["annotations"]["destructiveHint"])

    def test_known_examples_have_schema_properties(self):
        for name, arguments in server.EXAMPLES.items():
            with self.subTest(tool=name):
                schema = server.SCHEMAS[name]
                self.assertLessEqual(set(arguments), set(schema["properties"]))
                self.assertLessEqual(set(schema.get("required", [])), set(arguments))

    def test_op_based_kwargs_tools_advertise_valid_enums(self):
        for name in ("physics", "quantum_astro", "advanced_math", "compsci",
                     "exact", "chemistry", "signal", "optimization", "symbolic",
                     "unsupervised", "timeseries_model"):
            with self.subTest(tool=name):
                prop = TOOL_METADATA[name]["properties"]["op"]
                if name in ("exact", "compsci"):
                    self.assertIn("Supported identifiers:", prop["description"])
                else:
                    ops = prop["enum"]
                    self.assertTrue(ops)
                    self.assertEqual(len(ops), len(set(ops)))

    def test_required_metadata_does_not_overstate_op_dependent_arguments(self):
        for name, meta in TOOL_METADATA.items():
            if name not in server.TOOLS:
                continue
            schema = build_schema(server.TOOLS[name][0], meta)
            for required in schema.get("required", []):
                self.assertIn(required, schema["properties"])
        self.assertEqual(["op"], TOOL_METADATA["agreement"]["required"])
        self.assertIn("bland_altman", TOOL_METADATA["agreement"]["op_requirements"])

    def test_conditional_side_effect_annotations_are_conservative(self):
        self.assertTrue(TOOL_METADATA["board_stats"]["annotations"]["openWorldHint"])
        self.assertTrue(TOOL_METADATA["batch"]["annotations"]["openWorldHint"])
        self.assertFalse(TOOL_METADATA["evaluate"]["annotations"]["openWorldHint"])

    def test_canonical_catalog_is_15_and_carries_contract_annotations(self):
        listed = server.handle_rpc({"method": "tools/list", "id": 1})[1]["result"]["tools"]
        self.assertEqual(len(listed), 15)
        for item in listed:
            with self.subTest(tool=item["name"]):
                self.assertIn("outputSchema", item)
                self.assertEqual(item["outputSchema"]["type"], "object")
                self.assertIn("formatted", item["outputSchema"]["properties"])
                self.assertIn("result", item["outputSchema"]["properties"])
                self.assertTrue(item["annotations"]["readOnlyHint"])
                self.assertTrue(item["annotations"]["idempotentHint"])
                self.assertIn("Use:", item["description"])
                self.assertIn("Output:", item["description"])

    def test_families_reject_ambiguous_mixed_argument_shapes(self):
        with self.assertRaisesRegex(server.core.StatsError, "not both"):
            server._family_dispatch(("arithmetic",), "arithmetic",
                                    {"op": "add", "a": 2, "b": 3},
                                    op="add")
        self.assertEqual(server._family_dispatch(("arithmetic",), "arithmetic",
                         op="add", a=2, b=3)["result"], 5)

    def test_family_schema_has_one_typed_branch_per_legacy_member(self):
        for family, members in server.TOOL_FAMILIES.items():
            schema = server.SCHEMAS[family]
            self.assertEqual(schema["properties"]["tool"]["enum"], list(members))
            branches = schema["oneOf"]
            self.assertEqual([branch["properties"]["tool"]["const"]
                              for branch in branches], list(members))
            for branch in branches:
                self.assertGreater(len(branch["properties"]), 1)
                name = branch["properties"]["tool"]["const"]
                self.assertEqual(branch["additionalProperties"], server.LEGACY_SCHEMAS[name]["additionalProperties"])

    def test_operation_requirements_are_encoded_without_closing_alternatives(self):
        arithmetic = server.SCHEMAS["arithmetic"]
        add = next(c for c in arithmetic["allOf"]
                   if c["if"]["properties"]["op"]["const"] == "add")
        self.assertEqual(add["then"]["required"], ["a", "b"])
        # gcd/lcm permits either a+b or values; metadata intentionally leaves
        # that alternative open rather than falsely requiring one shape.
        constrained_ops = {c["if"]["properties"]["op"]["const"]
                           for c in arithmetic["allOf"]}
        self.assertNotIn("gcd", constrained_ops)

    def test_schema_fidelity_regressions(self):
        units = server.SCHEMAS["units"]["properties"]
        self.assertEqual(units["a"]["type"], "object")
        self.assertEqual(units["a"]["required"], ["value", "unit"])
        self.assertIn("sqrt", units["operation"]["enum"])
        self.assertEqual(server.SCHEMAS["bayes"]["properties"]["features"]["type"], "object")
        self.assertEqual(server.SCHEMAS["bayes"]["properties"]["evidence"]["type"], "array")
        self.assertIn("negative_binomial", server.SCHEMAS["count_regression"]["properties"]["family"]["enum"])
        self.assertIn("t_welch", server.SCHEMAS["hypothesis"]["properties"]["test"]["enum"])
        self.assertTrue(server.SCHEMAS["chemistry"]["additionalProperties"])
        self.assertFalse(server.SCHEMAS["units"]["additionalProperties"])
        self.assertEqual(server.SCHEMAS["plot"]["properties"]["spec"]["type"], ["object", "string"])
        self.assertIn("array", server.SCHEMAS["regression"]["properties"]["predict"]["type"])
        self.assertIn("number", server.SCHEMAS["symbolic"]["properties"]["rhs"]["type"])
        branches = {b["properties"]["tool"]["const"]: b for b in server.SCHEMAS["signal_analysis"]["oneOf"]}
        self.assertNotIn("minimize", branches["signal"]["properties"]["op"]["enum"])
        self.assertIn("minimize", branches["optimization"]["properties"]["op"]["enum"])
        self.assertIn("minimize", server.LEGACY_SCHEMAS["signal"]["properties"]["op"]["enum"])

    def test_fallback_covers_required_signature_parameters(self):
        for name, (fn, _) in server.TOOLS.items():
            schema = build_schema(fn, TOOL_METADATA[name])
            for param_name, param in inspect.signature(fn).parameters.items():
                if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                    continue
                self.assertIn(param_name, schema["properties"])


if __name__ == "__main__":
    unittest.main()
