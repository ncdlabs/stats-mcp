#!/usr/bin/env python3
"""Release audit: validate published schemas, examples and successful test calls.

Run from the repository with the development-only jsonschema package installed:
    python -m pip install jsonschema  # use an isolated virtual environment
    python scripts/audit_tool_schemas.py
No dependency is added to the server or its stdlib unittest suite. The audit
records JSON-serializable inputs from successful public function calls during
tests, including calls through the underlying physics/signal dispatchers.
"""
import inspect
import json
from pathlib import Path
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server  # noqa: E402
try:
    from jsonschema import Draft202012Validator as Validator
except ImportError:
    raise SystemExit("Install jsonschema in a development-only environment first.")


def main():
    os.chdir(ROOT)
    mapping = {fn.__code__: (name, inspect.signature(fn))
               for name, (fn, _) in server.LEGACY_TOOLS.items()}
    for name, fn in [("physics", server.physics_mod.physics),
                     ("physics", server.physics_em_mod.physics_em),
                     ("signal", server.signal_opt_mod.signal_opt)]:
        mapping[fn.__code__] = (name, inspect.signature(fn))
    fixtures, pending = {}, {}

    def hook(frame, event, value):
        if frame.f_code not in mapping:
            return
        name, signature = mapping[frame.f_code]
        if event == "call":
            args = {}
            for key, param in signature.parameters.items():
                if key not in frame.f_locals:
                    continue
                arg = frame.f_locals[key]
                if param.kind == param.VAR_KEYWORD:
                    args.update(arg)
                elif arg != param.default:
                    args[key] = arg
            try:
                pending[id(frame)] = json.loads(json.dumps(args, allow_nan=False))
            except (TypeError, ValueError):
                pass
        elif event == "return":
            args = pending.pop(id(frame), None)
            if args is None or not isinstance(value, dict):
                return
            try:
                output = json.loads(json.dumps(value, allow_nan=False))
                ident = json.dumps(args, sort_keys=True)
            except (TypeError, ValueError):
                return
            fixtures.setdefault(name, {})[ident] = (args, output)

    sys.setprofile(hook)
    try:
        result = unittest.TextTestRunner(verbosity=0).run(
            unittest.defaultTestLoader.discover(str(ROOT), pattern="test_*.py"))
    finally:
        sys.setprofile(None)
    if not result.wasSuccessful():
        return 1
    errors = []
    schemas = server.SCHEMAS
    outputs = {name: meta["output_schema"] for name, meta in server.TOOL_METADATA.items()}
    for schema in (*schemas.values(), *outputs.values()):
        Validator.check_schema(schema)
    inputs = {name: Validator(schema) for name, schema in schemas.items()}
    results = {name: Validator(schema) for name, schema in outputs.items()}
    family_for = {member: family for family, members in server.TOOL_FAMILIES.items()
                  for member in members}
    counts = {"published": 0, "legacy": 0, "family": 0, "output": 0}

    def check(validator, name, payload, category):
        counts[category] += 1
        for error in validator.iter_errors(payload):
            errors.append(f"{name} {category} {list(error.path)}: {error.message}; payload={str(payload)[:500]}")

    for name, args in server.EXAMPLES.items():
        check(inputs[name], name, args, "published")
        if name in family_for:
            check(inputs[family_for[name]], family_for[name], {"tool": name, **args}, "published")
    for name, cases in fixtures.items():
        for args, output in cases.values():
            check(inputs[name], name, args, "legacy")
            check(results[name], name, output, "output")
            if name in family_for:
                family = family_for[name]
                member = name
                if family == "signal_analysis":
                    member = ("signal" if args.get("op") in server.CANONICAL_OPERATION_ENUMS["signal"]
                              else "optimization")
                check(inputs[family], family, {"tool": member, **args}, "family")
                check(results[family], family, output, "output")
    print(f"Schema audit: {len(fixtures)} exercised legacy tools; checks {counts}")
    for error in errors[:40]:
        print(error, file=sys.stderr)
    print(f"{len(errors)} schema validation failures")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
