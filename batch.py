#!/usr/bin/env python3
"""Batch/chained tool calls: intermediates never pass through the model.

A batch is a list of steps, each ``{"id": ..., "tool": ..., "arguments":
{...}}``.  Any argument value (at any nesting depth) may be a reference
``{"$ref": "<step_id>"}`` (the step's whole result) or
``{"$ref": "<step_id>.<path>"}`` where path walks dict keys / list
indices, e.g. ``{"$ref": "mean.result"}``.  References may only point
at earlier steps, so a batch is a straight-line program: deterministic,
no loops, no hidden state.

Failure policy: ``on_error="stop"`` (default) aborts at the first
failing step and reports it; ``on_error="continue"`` runs independent
steps and marks steps whose references touch a failed step as skipped
(never silently fed a placeholder).  Nested batches are refused --
one level of chaining is the contract, which keeps the step cap a
real bound on work.
"""
from core import StatsError

MAX_STEPS = 50
MAX_REF_DEPTH = 32


def _resolve(value, results, depth=0):
    """Replace {"$ref": ...} nodes with earlier step results."""
    if depth > MAX_REF_DEPTH:
        raise StatsError("batch arguments nested too deeply")
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            ref = value["$ref"]
            if not isinstance(ref, str) or not ref.strip():
                raise StatsError("$ref must be a non-empty string")
            parts = ref.split(".")
            step_id, path = parts[0], parts[1:]
            if step_id not in results:
                raise StatsError(
                    f"$ref {ref!r}: no earlier step with id {step_id!r}")
            node = results[step_id]
            if isinstance(node, dict) and node.get("_batch_failed"):
                raise _RefFailed(step_id)
            for part in path:
                if isinstance(node, dict) and part in node:
                    node = node[part]
                elif isinstance(node, list) and part.isdigit() \
                        and int(part) < len(node):
                    node = node[int(part)]
                else:
                    raise StatsError(
                        f"$ref {ref!r}: no {part!r} in step {step_id!r} result")
            return node
        return {k: _resolve(v, results, depth + 1)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, results, depth + 1) for v in value]
    return value


class _RefFailed(Exception):
    def __init__(self, step_id):
        self.step_id = step_id


def run_batch(steps, dispatch, on_error="stop"):
    """Run steps via dispatch(tool_name, arguments) -> result dict."""
    if on_error not in ("stop", "continue"):
        raise StatsError('on_error must be "stop" or "continue"')
    if not isinstance(steps, list) or not steps:
        raise StatsError("steps must be a non-empty list")
    if len(steps) > MAX_STEPS:
        raise StatsError(f"batch is capped at {MAX_STEPS} steps")
    results, out_steps, seen_ids = {}, [], set()
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise StatsError(f"steps[{i}] must be an object")
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            raise StatsError(f"steps[{i}].tool must be a tool name string")
        if tool == "batch":
            raise StatsError("nested batch steps are not allowed")
        step_id = step.get("id", f"step{i + 1}")
        if not isinstance(step_id, str) or not step_id \
                or "." in step_id or step_id in seen_ids:
            raise StatsError(
                f"steps[{i}].id must be a unique string without '.'")
        seen_ids.add(step_id)
        arguments = step.get("arguments", {})
        if not isinstance(arguments, dict):
            raise StatsError(f"steps[{i}].arguments must be an object")
        try:
            resolved = _resolve(arguments, results)
        except _RefFailed as exc:
            entry = {"id": step_id, "tool": tool, "ok": False,
                     "skipped": True,
                     "error": f"skipped: depends on failed step "
                              f"{exc.step_id!r}"}
            out_steps.append(entry)
            results[step_id] = {"_batch_failed": True}
            if on_error == "stop":
                break
            continue
        try:
            result = dispatch(tool, resolved)
        except StatsError as exc:
            entry = {"id": step_id, "tool": tool, "ok": False,
                     "error": str(exc)}
            out_steps.append(entry)
            results[step_id] = {"_batch_failed": True}
            if on_error == "stop":
                break
            continue
        if not isinstance(result, dict):
            raise StatsError(f"tool {tool!r} returned a non-object result")
        results[step_id] = result
        out_steps.append({"id": step_id, "tool": tool, "ok": True,
                          "result": result})
    ok = all(s["ok"] for s in out_steps) and len(out_steps) == len(steps)
    lines = []
    for s in out_steps:
        if s["ok"]:
            formatted = s["result"].get("formatted")
            lines.append(f"{s['id']} ({s['tool']}): "
                         f"{formatted if formatted is not None else s['result'].get('result')}")
        else:
            lines.append(f"{s['id']} ({s['tool']}): ERROR {s['error']}")
    return {
        "result": out_steps,
        "steps": out_steps,
        "ok": ok,
        "completed": sum(1 for s in out_steps if s["ok"]),
        "total": len(steps),
        "formatted": "\n".join(lines),
        "method": "batch: steps run in order server-side; $ref values "
                  "are substituted from earlier results, never via the model",
    }
