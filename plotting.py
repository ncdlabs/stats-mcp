"""Deterministic, dependency-free SVG plotting.

One entry point, :func:`plot`, renders line, scatter, bar, and histogram
charts as a self-contained SVG string and returns the underlying data and
the normalized spec alongside it, so a caller can always show / verify the
numbers behind the picture::

    result = plot({"kind": "line", "title": "y = sin(x)",
                   "series": [{"name": "sin", "expression": "sin(x)",
                               "x_min": -3.14, "x_max": 3.14, "n": 100}]})
    result["svg"]   # str, byte-identical for identical input
    result["data"]  # {"series": [{"name": ..., "points": [[x, y], ...]}]}
    result["spec"]  # normalized, JSON-serializable spec that was rendered

Shorthand keyword form is equivalent::

    plot("bar", categories=["a", "b"], values=[3, -1], title="Counts")
    plot("histogram", values=[1, 2, 2, 3], bins=4)
    plot("scatter", x=[1, 2], y=[2, 4])

Expressions (``"sin(x) + x**2"``) are evaluated by walking a whitelisted
AST -- never ``eval``/``exec``/``compile``.  Allowed: ``x``, ``pi``, ``e``,
``tau``, numeric constants, ``+ - * / // % **``, unary ``+``/``-``, and
calls to ``sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10
sqrt abs min max floor ceil``.  No attributes, subscripts, lambdas,
comprehensions, keywords, or other names.  Points where the expression is
undefined (domain error, division by zero, overflow, non-finite result)
become gaps (``y is None`` in the underlying data) instead of failing the
whole chart; a chart where every sampled point is undefined is rejected.

Safety / size caps (all enforced, all exported as constants): series count,
points per series and in total, categories, histogram bins, label length
(truncated with an ellipsis), expression length and AST node count, and
canvas dimensions.  Every label is XML-escaped, control characters are
stripped, and the SVG contains no scripts or external references.
"""

from __future__ import annotations

import ast
import math
from xml.sax.saxutils import escape as _xml_escape

__all__ = [
    "plot",
    "plot_svg",
    "evaluate_expression",
    "MAX_SERIES",
    "MAX_POINTS_PER_SERIES",
    "MAX_TOTAL_POINTS",
    "MAX_CATEGORIES",
    "MAX_BINS",
    "MAX_LABEL_LENGTH",
    "MAX_EXPRESSION_LENGTH",
    "MAX_EXPRESSION_NODES",
    "MIN_WIDTH",
    "MAX_WIDTH",
    "MIN_HEIGHT",
    "MAX_HEIGHT",
    "CHART_KINDS",
]

CHART_KINDS = ("line", "scatter", "bar", "histogram")

MAX_SERIES = 20
MAX_POINTS_PER_SERIES = 5_000
MAX_TOTAL_POINTS = 10_000
MAX_CATEGORIES = 200
MAX_BINS = 200
MAX_LABEL_LENGTH = 200
MAX_EXPRESSION_LENGTH = 500
MAX_EXPRESSION_NODES = 200
MIN_WIDTH, MAX_WIDTH = 200, 2_000
MIN_HEIGHT, MAX_HEIGHT = 150, 1_500

_PALETTE = (
    "#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#4f46e5", "#b45309",
)
_INK = "#111827"
_MUTED = "#6b7280"
_GRID = "#e5e7eb"
_AXIS = "#9ca3af"


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _num(value, what: str) -> float:
    if not _is_number(value):
        raise ValueError(f"{what} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return out


def _nums(values, what: str, cap: int = MAX_POINTS_PER_SERIES) -> list[float]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{what} must be a sequence of numbers")
    items = list(values)
    if len(items) > cap:
        raise ValueError(f"{what} has {len(items)} items; cap is {cap}")
    return [_num(v, f"{what}[{i}]") for i, v in enumerate(items)]


def _label(value, what: str = "label") -> str:
    """Coerce to text, strip control chars, truncate to the label cap."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    cleaned = "".join(
        ch if (ch == "\t" or ord(ch) >= 0x20) and ord(ch) != 0x7F else " "
        for ch in value
    ).strip()
    if len(cleaned) > MAX_LABEL_LENGTH:
        cleaned = cleaned[: MAX_LABEL_LENGTH - 1].rstrip() + "…"
    return cleaned


def _esc(text: str) -> str:
    return _xml_escape(text, {'"': "&quot;", "'": "&apos;"})


def _dim(value, what: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be an integer between {lo} and {hi}")
    if int(value) != value or not lo <= int(value) <= hi:
        raise ValueError(f"{what} must be an integer between {lo} and {hi}")
    return int(value)


def _fmt(value: float) -> str:
    """Fixed coordinate formatting: deterministic, no exponent noise."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def _tick_fmt(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e6 or abs(value) < 1e-3:
        return f"{value:.3g}"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


# --------------------------------------------------------------------------
# Safe expression evaluation (whitelisted AST walk; no eval/exec/compile)
# --------------------------------------------------------------------------

_FUNCTIONS = {
    "sin": (math.sin, 1, 1), "cos": (math.cos, 1, 1), "tan": (math.tan, 1, 1),
    "asin": (math.asin, 1, 1), "acos": (math.acos, 1, 1),
    "atan": (math.atan, 1, 1), "atan2": (math.atan2, 2, 2),
    "sinh": (math.sinh, 1, 1), "cosh": (math.cosh, 1, 1),
    "tanh": (math.tanh, 1, 1), "exp": (math.exp, 1, 1),
    "log": (math.log, 1, 2), "log10": (math.log10, 1, 1),
    "sqrt": (math.sqrt, 1, 1), "abs": (abs, 1, 1),
    "min": (min, 1, 8), "max": (max, 1, 8),
    "floor": (lambda v: float(math.floor(v)), 1, 1),
    "ceil": (lambda v: float(math.ceil(v)), 1, 1),
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


def _parse_expression(expression) -> ast.Expression:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"expression is {len(expression)} chars; cap is {MAX_EXPRESSION_LENGTH}"
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_EXPRESSION_NODES:
        raise ValueError(
            f"expression has {len(nodes)} AST nodes; cap is {MAX_EXPRESSION_NODES}"
        )
    call_func_ids = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    for node in nodes:
        _validate_node(node, call_func_ids)
    return tree


def _validate_node(node: ast.AST, call_func_ids=frozenset()) -> None:
    if isinstance(node, ast.Expression):
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BINOPS):
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("keyword arguments are not allowed in expressions")
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise ValueError("only whitelisted math functions may be called")
        _, lo, hi = _FUNCTIONS[node.func.id]
        if not lo <= len(node.args) <= hi:
            raise ValueError(
                f"{node.func.id}() takes {lo}" + (f"-{hi}" if hi != lo else "")
                + f" argument(s), got {len(node.args)}"
            )
        return
    if isinstance(node, ast.Name):
        if id(node) in call_func_ids:
            return  # function name of a Call; validated with the Call itself
        if node.id != "x" and node.id not in _CONSTANTS:
            raise ValueError(f"name not allowed in expression: {node.id!r}")
        return
    if isinstance(node, ast.Constant):
        if not _is_number(node.value) or not math.isfinite(float(node.value)):
            raise ValueError("only finite numeric constants are allowed")
        return
    if isinstance(node, (ast.Load,) + _BINOPS + (ast.UAdd, ast.USub)):
        return
    raise ValueError(f"syntax not allowed in expression: {type(node).__name__}")


def _eval_node(node: ast.AST, x: float) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, x)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"name not allowed in expression: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand, x)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, x)
        right = _eval_node(node.right, x)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        # Pow: guard the classic overflow / complex-result traps.
        if abs(right) > 1000:
            raise ValueError("exponent magnitude too large")
        result = left ** right
        if isinstance(result, complex):
            raise ValueError("expression produced a complex result")
        return result
    if isinstance(node, ast.Call):
        func, _, _ = _FUNCTIONS[node.func.id]  # validated before evaluation
        return float(func(*[_eval_node(arg, x) for arg in node.args]))
    raise ValueError(f"syntax not allowed in expression: {type(node).__name__}")


def evaluate_expression(expression: str, x: float) -> float:
    """Evaluate a whitelisted math expression at ``x``.

    Raises ``ValueError`` for disallowed syntax/names and for undefined or
    non-finite results (domain errors, division by zero, overflow).
    """
    tree = _parse_expression(expression)
    x = _num(x, "x")
    try:
        result = _eval_node(tree, x)
    except (ArithmeticError, ValueError) as exc:
        raise ValueError(f"expression undefined at x={x!r}: {exc}") from exc
    if not math.isfinite(result):
        raise ValueError(f"expression is not finite at x={x!r}")
    return result


def _sample_expression(series: dict, name: str):
    expression = series.get("expression", series.get("function", series.get("func")))
    tree = _parse_expression(expression)
    x_range = series.get("x_range", series.get("range"))
    if x_range is not None:
        bounds = _nums(x_range, f"series {name!r} range", cap=2)
        if len(bounds) != 2:
            raise ValueError(f"series {name!r} range must be [x_min, x_max]")
        x_min, x_max = bounds
    else:
        x_min = _num(series.get("x_min", -10.0), f"series {name!r} x_min")
        x_max = _num(series.get("x_max", 10.0), f"series {name!r} x_max")
    if not x_min < x_max:
        raise ValueError(f"series {name!r} requires x_min < x_max")
    n = series.get("n", series.get("samples", 200))
    n = _dim(n, f"series {name!r} n", 2, MAX_POINTS_PER_SERIES)
    points = []
    for i in range(n):
        x = x_max if i == n - 1 else x_min + (x_max - x_min) * i / (n - 1)
        try:
            y = _eval_node(tree, x)
            if not math.isfinite(y):
                y = None
        except (ArithmeticError, ValueError):
            y = None
        points.append([x, y])
    if all(y is None for _, y in points):
        raise ValueError(f"series {name!r} expression is undefined on its whole range")
    spec = {"name": name, "source": "expression", "expression": expression.strip(),
            "x_min": x_min, "x_max": x_max, "n": n}
    return points, spec


# --------------------------------------------------------------------------
# Spec normalization -> underlying data
# --------------------------------------------------------------------------

def _series_points(series: dict, kind: str, index: int):
    if not isinstance(series, dict):
        raise ValueError(f"series[{index}] must be an object")
    name = _label(series.get("name", series.get("label", f"Series {index + 1}")),
                  "series name") or f"Series {index + 1}"
    if any(k in series for k in ("expression", "function", "func")):
        if kind not in ("line", "scatter"):
            raise ValueError("expression series are only supported for line/scatter")
        return name, *_sample_expression(series, name)
    if "points" in series:
        raw = series["points"]
        if isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
            raise ValueError(f"series {name!r} points must be [[x, y], ...]")
        pairs = list(raw)
        if len(pairs) > MAX_POINTS_PER_SERIES:
            raise ValueError(
                f"series {name!r} has {len(pairs)} points; cap is {MAX_POINTS_PER_SERIES}")
        points = []
        for i, pair in enumerate(pairs):
            xy = _nums(pair, f"series {name!r} points[{i}]", cap=2)
            if len(xy) != 2:
                raise ValueError(f"series {name!r} points[{i}] must be [x, y]")
            points.append(xy)
        if not points:
            raise ValueError(f"series {name!r} has no points")
        return name, points, {"name": name, "source": "points", "n": len(points)}
    y_raw = series.get("y", series.get("values", series.get("data")))
    if y_raw is None:
        raise ValueError(f"series {name!r} needs x/y, points, values, or expression")
    y = _nums(y_raw, f"series {name!r} y")
    if not y:
        raise ValueError(f"series {name!r} has no points")
    if "x" in series and series["x"] is not None:
        x = _nums(series["x"], f"series {name!r} x")
        if len(x) != len(y):
            raise ValueError(
                f"series {name!r} x/y length mismatch: {len(x)} != {len(y)}")
    elif kind == "scatter":
        raise ValueError(f"scatter series {name!r} requires x and y (or points)")
    else:
        x = [float(i) for i in range(len(y))]
    points = [[a, b] for a, b in zip(x, y)]
    return name, points, {"name": name, "source": "xy", "n": len(points)}


def _normalize(spec: dict):
    kind = spec.get("kind", spec.get("chart_type", spec.get("type")))
    if kind not in CHART_KINDS:
        raise ValueError(f"kind must be one of {CHART_KINDS}, got {kind!r}")
    title = _label(spec.get("title", ""), "title")
    x_label = _label(spec.get("x_label", spec.get("xlabel", "")), "x_label")
    y_label = _label(spec.get("y_label", spec.get("ylabel", "")), "y_label")
    width = _dim(spec.get("width", 640), "width", MIN_WIDTH, MAX_WIDTH)
    height = _dim(spec.get("height", 400), "height", MIN_HEIGHT, MAX_HEIGHT)
    base = {"kind": kind, "title": title, "x_label": x_label, "y_label": y_label,
            "width": width, "height": height}

    if kind == "histogram":
        values = _nums(spec.get("values", spec.get("data", spec.get("x"))),
                       "histogram values", cap=MAX_TOTAL_POINTS)
        if not values:
            raise ValueError("histogram requires at least one value")
        bins_arg = spec.get("bins", spec.get("bin_count", 10))
        if isinstance(bins_arg, (list, tuple)):
            edges = _nums(bins_arg, "histogram bin edges", cap=MAX_BINS + 1)
            if len(edges) < 2:
                raise ValueError("histogram bin edges need at least two values")
            if any(b <= a for a, b in zip(edges, edges[1:])):
                raise ValueError("histogram bin edges must be strictly increasing")
        else:
            count = _dim(bins_arg, "histogram bins", 1, MAX_BINS)
            lo, hi = min(values), max(values)
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            step = (hi - lo) / count
            edges = [lo + step * i for i in range(count)] + [hi]
        counts = [0] * (len(edges) - 1)
        outside = 0
        for v in values:
            if v < edges[0] or v > edges[-1]:
                outside += 1
            elif v == edges[-1]:
                counts[-1] += 1  # last bin is right-inclusive
            else:
                for i in range(len(counts)):
                    if edges[i] <= v < edges[i + 1]:
                        counts[i] += 1
                        break
        data = {
            "bins": [{"left": edges[i], "right": edges[i + 1], "count": counts[i]}
                     for i in range(len(counts))],
            "edges": edges, "counts": counts,
            "n": len(values), "outside_range": outside,
            "min": min(values), "max": max(values),
        }
        return base, {**base, "bins": len(counts), "edges": edges}, data

    raw_series = spec.get("series", spec.get("datasets"))
    if raw_series is None:
        single = {k: spec[k] for k in
                  ("x", "y", "values", "data", "points", "expression", "function",
                   "func", "x_min", "x_max", "x_range", "range", "n", "samples",
                   "name", "label") if k in spec}
        if not single:
            raise ValueError("spec requires series, or x/y, values, or expression")
        raw_series = [single]
    if isinstance(raw_series, (str, bytes)) or not hasattr(raw_series, "__iter__"):
        raise ValueError("series must be a list of objects")
    raw_series = list(raw_series)
    if not raw_series:
        raise ValueError("at least one series is required")
    if len(raw_series) > MAX_SERIES:
        raise ValueError(f"{len(raw_series)} series; cap is {MAX_SERIES}")

    if kind == "bar":
        categories_raw = spec.get("categories", spec.get("labels"))
        series_values, series_specs = [], []
        for i, s in enumerate(raw_series):
            if not isinstance(s, dict):
                raise ValueError(f"series[{i}] must be an object")
            name = _label(s.get("name", s.get("label", f"Series {i + 1}")),
                          "series name") or f"Series {i + 1}"
            values = _nums(s.get("values", s.get("y", s.get("data"))),
                           f"series {name!r} values", cap=MAX_CATEGORIES)
            if not values:
                raise ValueError(f"series {name!r} has no values")
            series_values.append({"name": name, "values": values})
            series_specs.append({"name": name, "source": "values", "n": len(values)})
        n_cat = len(series_values[0]["values"])
        if any(len(s["values"]) != n_cat for s in series_values):
            raise ValueError("all bar series must have the same number of values")
        if categories_raw is None:
            categories = [str(i + 1) for i in range(n_cat)]
        else:
            if isinstance(categories_raw, (str, bytes)) or \
                    not hasattr(categories_raw, "__iter__"):
                raise ValueError("categories must be a list of labels")
            categories = [_label(c, "category") for c in categories_raw]
            if len(categories) != n_cat:
                raise ValueError(
                    f"categories/values length mismatch: {len(categories)} != {n_cat}")
        if n_cat > MAX_CATEGORIES:
            raise ValueError(f"{n_cat} categories; cap is {MAX_CATEGORIES}")
        if n_cat * len(series_values) > MAX_TOTAL_POINTS:
            raise ValueError(f"bar values exceed total cap of {MAX_TOTAL_POINTS}")
        data = {"categories": categories, "series": series_values}
        return base, {**base, "categories": categories, "series": series_specs}, data

    series_data, series_specs, total = [], [], 0
    for i, s in enumerate(raw_series):
        name, points, s_spec = _series_points(s, kind, i)
        total += len(points)
        if total > MAX_TOTAL_POINTS:
            raise ValueError(f"total points exceed cap of {MAX_TOTAL_POINTS}")
        series_data.append({"name": name, "points": points})
        series_specs.append(s_spec)
    return base, {**base, "series": series_specs}, {"series": series_data}


# --------------------------------------------------------------------------
# SVG rendering (deterministic: fixed palette, fixed formatting, no ids)
# --------------------------------------------------------------------------

def _nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    raw_step = (hi - lo) / target
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw_step)
    start = math.ceil(lo / step) * step
    ticks, value = [], start
    while value <= hi + step * 1e-9 and len(ticks) < 20:
        ticks.append(round(value, 10))
        value += step
    return ticks or [lo, hi]


def _domain(values: list[float], include_zero: bool = False):
    lo, hi = min(values), max(values)
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if lo == hi:
        pad = abs(lo) * 0.1 or 0.5
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.05
    return (lo if include_zero and lo == 0 else lo - pad,
            hi if include_zero and hi == 0 else hi + pad)


def _render(base: dict, data: dict) -> str:
    kind, width, height = base["kind"], base["width"], base["height"]
    title, x_label, y_label = base["title"], base["x_label"], base["y_label"]

    if kind == "histogram":
        x_lo, x_hi = data["edges"][0], data["edges"][-1]
        y_lo, y_hi = _domain([float(c) for c in data["counts"]], include_zero=True)
        legend = []
        categories = None
    elif kind == "bar":
        categories = data["categories"]
        x_lo, x_hi = 0.0, float(len(categories))
        y_lo, y_hi = _domain(
            [v for s in data["series"] for v in s["values"]], include_zero=True)
        legend = [s["name"] for s in data["series"]] if len(data["series"]) > 1 else []
    else:
        categories = None
        xs = [p[0] for s in data["series"] for p in s["points"]]
        ys = [p[1] for s in data["series"] for p in s["points"] if p[1] is not None]
        x_lo, x_hi = _domain(xs)
        y_lo, y_hi = _domain(ys)
        legend = [s["name"] for s in data["series"]] if len(data["series"]) > 1 else []

    rotate_cats = bool(categories) and (
        len(categories) > 8 or max(len(c) for c in categories) > 12)
    top = (36 if title else 16) + (18 if legend else 0)
    bottom = height - (64 if x_label else 44) - (28 if rotate_cats else 0)
    left, right = 64, width - 20
    if right - left < 50 or bottom - top < 50:
        raise ValueError("canvas too small for labels; increase width/height")

    def sx(v: float) -> float:
        return left + (v - x_lo) / (x_hi - x_lo) * (right - left)

    def sy(v: float) -> float:
        return bottom - (v - y_lo) / (y_hi - y_lo) * (bottom - top)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(title or kind + " chart")}" '
        f'font-family="sans-serif" font-size="12" fill="{_INK}">',
        f"<title>{_esc(title or kind + ' chart')}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    if title:
        title_size = 15 if len(title) * 9 <= width - 20 else max(
            10, int((width - 20) / max(len(title), 1) * 1.6))
        out.append(f'<text x="{_fmt(width / 2)}" y="22" text-anchor="middle" '
                   f'font-size="{title_size}" font-weight="600">{_esc(title)}</text>')
    if legend:
        # Show only as many legend entries as fit; the rest stay in data/spec.
        shown, used = [], 0
        for name in legend:
            entry_w = 14 + 7 * min(len(name), 24) + 12
            if used + entry_w > right - left and shown:
                break
            shown.append(name)
            used += entry_w
        legend = shown
        lx = right
        for i in reversed(range(len(legend))):
            label = legend[i] if len(legend[i]) <= 24 else legend[i][:23] + "…"
            text_w = 14 + 7 * len(label)
            lx -= text_w
            ly = top - 8
            out.append(f'<rect x="{_fmt(lx)}" y="{_fmt(ly - 9)}" width="10" '
                       f'height="10" fill="{_PALETTE[i % len(_PALETTE)]}"/>')
            out.append(f'<text x="{_fmt(lx + 14)}" y="{_fmt(ly)}">{_esc(label)}</text>')
            lx -= 12

    # Y grid + ticks, then axes.
    for tick in _nice_ticks(y_lo, y_hi):
        y = sy(tick)
        out.append(f'<line x1="{left}" y1="{_fmt(y)}" x2="{right}" y2="{_fmt(y)}" '
                   f'stroke="{_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{left - 6}" y="{_fmt(y + 4)}" text-anchor="end" '
                   f'fill="{_MUTED}">{_esc(_tick_fmt(tick))}</text>')
    if kind == "bar":
        slot = (right - left) / len(categories)
        label_step = max(1, math.ceil(len(categories) / 30))  # thin crowded labels
        for i, cat in enumerate(categories):
            if i % label_step:
                continue
            cx = left + slot * (i + 0.5)
            if rotate_cats:
                out.append(
                    f'<text x="{_fmt(cx)}" y="{bottom + 14}" text-anchor="end" '
                    f'fill="{_MUTED}" transform="rotate(-30 {_fmt(cx)} {bottom + 14})">'
                    f'{_esc(cat)}</text>')
            else:
                out.append(f'<text x="{_fmt(cx)}" y="{bottom + 16}" '
                           f'text-anchor="middle" fill="{_MUTED}">{_esc(cat)}</text>')
    else:
        for tick in _nice_ticks(x_lo, x_hi):
            x = sx(tick)
            out.append(f'<line x1="{_fmt(x)}" y1="{top}" x2="{_fmt(x)}" y2="{bottom}" '
                       f'stroke="{_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{_fmt(x)}" y="{bottom + 16}" text-anchor="middle" '
                       f'fill="{_MUTED}">{_esc(_tick_fmt(tick))}</text>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
               f'stroke="{_AXIS}" stroke-width="1"/>')
    out.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
               f'stroke="{_AXIS}" stroke-width="1"/>')
    if y_lo < 0 < y_hi:  # zero baseline for signed data
        out.append(f'<line x1="{left}" y1="{_fmt(sy(0.0))}" x2="{right}" '
                   f'y2="{_fmt(sy(0.0))}" stroke="{_AXIS}" stroke-width="1"/>')
    if x_label:
        out.append(f'<text x="{_fmt((left + right) / 2)}" y="{height - 8}" '
                   f'text-anchor="middle">{_esc(x_label)}</text>')
    if y_label:
        cy = (top + bottom) / 2
        out.append(f'<text x="16" y="{_fmt(cy)}" text-anchor="middle" '
                   f'transform="rotate(-90 16 {_fmt(cy)})">{_esc(y_label)}</text>')

    out.append("<g>")
    if kind == "histogram":
        for b in data["bins"]:
            x0, x1 = sx(b["left"]), sx(b["right"])
            y0, y1 = sy(float(b["count"])), sy(0.0)
            out.append(
                f'<rect x="{_fmt(x0 + 0.5)}" y="{_fmt(y0)}" '
                f'width="{_fmt(max(x1 - x0 - 1, 0.5))}" height="{_fmt(y1 - y0)}" '
                f'fill="{_PALETTE[0]}"><title>{_esc(_tick_fmt(b["left"]))} to '
                f'{_esc(_tick_fmt(b["right"]))}: {b["count"]}</title></rect>')
    elif kind == "bar":
        slot = (right - left) / len(categories)
        n_series = len(data["series"])
        bar_w = slot * 0.8 / n_series
        for si, series in enumerate(data["series"]):
            color = _PALETTE[si % len(_PALETTE)]
            for ci, value in enumerate(series["values"]):
                x = left + slot * ci + slot * 0.1 + bar_w * si
                y0, y1 = sy(max(value, 0.0)), sy(min(value, 0.0))
                label = f"{series['name']}: {categories[ci]} = {_tick_fmt(value)}" \
                    if n_series > 1 else f"{categories[ci]} = {_tick_fmt(value)}"
                out.append(
                    f'<rect x="{_fmt(x)}" y="{_fmt(y0)}" width="{_fmt(bar_w)}" '
                    f'height="{_fmt(y1 - y0)}" fill="{color}">'
                    f'<title>{_esc(label)}</title></rect>')
    else:
        for si, series in enumerate(data["series"]):
            color = _PALETTE[si % len(_PALETTE)]
            points = series["points"]
            if kind == "line":
                segments, current = [], []
                for x, y in points:
                    if y is None:
                        if current:
                            segments.append(current)
                            current = []
                    else:
                        current.append((x, y))
                if current:
                    segments.append(current)
                for segment in segments:
                    if len(segment) == 1:
                        x, y = segment[0]
                        out.append(f'<circle cx="{_fmt(sx(x))}" cy="{_fmt(sy(y))}" '
                                   f'r="3" fill="{color}"/>')
                    else:
                        pts = " ".join(f"{_fmt(sx(x))},{_fmt(sy(y))}" for x, y in segment)
                        out.append(f'<polyline points="{pts}" fill="none" '
                                   f'stroke="{color}" stroke-width="2" '
                                   f'stroke-linejoin="round"/>')
                if len(points) <= 50:
                    for x, y in points:
                        if y is not None:
                            out.append(f'<circle cx="{_fmt(sx(x))}" cy="{_fmt(sy(y))}" '
                                       f'r="2.5" fill="{color}"/>')
            else:  # scatter
                for x, y in points:
                    if y is not None:
                        out.append(f'<circle cx="{_fmt(sx(x))}" cy="{_fmt(sy(y))}" '
                                   f'r="3" fill="{color}" fill-opacity="0.8"/>')
    out.append("</g></svg>")
    return "".join(out)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def plot(spec=None, data=None, **kwargs) -> dict:
    """Render a chart; return ``{"svg", "data", "spec"}``.

    ``spec`` is a dict (see module docstring) or a kind string
    (``"line"``/``"scatter"``/``"bar"``/``"histogram"``) with the rest as
    keyword arguments.  ``data`` is shorthand for the primary values/points.
    Raises ``ValueError`` on any invalid or over-cap input.
    """
    if isinstance(spec, str):
        merged = {"kind": spec}
    elif isinstance(spec, dict):
        merged = dict(spec)
    elif spec is None:
        merged = {}
    else:
        raise ValueError("spec must be a dict or a chart kind string")
    if data is not None:
        merged.setdefault("data", data)
    merged.update(kwargs)
    base, normalized_spec, underlying = _normalize(merged)
    return {"svg": _render(base, underlying), "data": underlying,
            "spec": normalized_spec}


def plot_svg(spec=None, data=None, **kwargs) -> str:
    """Convenience wrapper returning only the SVG string."""
    return plot(spec, data, **kwargs)["svg"]
