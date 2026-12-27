#!/usr/bin/env python3
"""Deterministic math/statistics MCP server.

Transports: HTTP POST /mcp (JSON-RPC), POST /v1/tools/<name>,
GET /healthz; or --stdio newline JSON-RPC.
Optional bearer auth: STATS_MCP_TOKENS_FILE JSON
{client_name: {"token": "..."}}. Unset = open, local/dev only;
never expose an unauthenticated instance beyond localhost.
"""
import hmac
import inspect
import json
import math
import multiprocessing
import os
try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import algebra as algebra_mod  # noqa: E402
import board as board_mod  # noqa: E402
import compare as compare_mod  # noqa: E402
import core  # noqa: E402
import dates as dates_mod  # noqa: E402
import units as units_mod  # noqa: E402
import advanced as advanced_mod  # noqa: E402
import compsci as compsci_mod  # noqa: E402
import physics as physics_mod  # noqa: E402
import physics_em as physics_em_mod  # noqa: E402
import quantum_astro as quantum_astro_mod  # noqa: E402
import exact as exact_mod  # noqa: E402
import chemistry as chemistry_mod  # noqa: E402
import signal_opt as signal_opt_mod  # noqa: E402
import plotting as plotting_mod  # noqa: E402
import symbolic as symbolic_mod  # noqa: E402


def _physics(op, digits=None, rounding="half_even", **kw):
    """General physics: mechanics/energy/momentum/rotation/gravitation/
    fluids/SHM plus thermo/waves/optics/electricity/magnetism/circuits.
    SI units; op selects the equation (see README)."""
    try:
        return physics_mod.physics(op, digits=digits, rounding=rounding, **kw)
    except core.StatsError as exc:
        if "unknown" not in str(exc):
            raise
    return physics_em_mod.physics_em(op, digits=digits, rounding=rounding, **kw)

TOOLS = {
    "evaluate": (core.evaluate, "Safe expression evaluator: arithmetic, "
                 "powers/roots, log/exp, trig, factorial, gcd/lcm, constants, variables"),
    "arithmetic": (core.arithmetic, "Named arithmetic basic→advanced: "
                   "add..power/root/log_base, comb/perm, prime test/factors, fractions"),
    "percent_ratio": (core.percent_ratio, "Percent of/change/points, ratio "
                      "simplify, proportion, rates, markup/margin, weighted average"),
    "describe": (core.describe, "Descriptive statistics for a number list"),
    "distribution": (core.distribution, "normal/binomial/poisson/exponential/"
                     "uniform/beta/gamma/chi_square/t/f pdf|cdf|sf|quantile|mean|variance"),
    "correlation": (core.correlation, "Pearson/Spearman/Kendall correlation"),
    "regression": (core.regression, "OLS simple/polynomial/multiple regression "
                   "with SE/t/p/R²/prediction intervals"),
    "logistic_regression": (core.logistic_regression, "1-feature logistic regression"),
    "hypothesis": (core.hypothesis, "t/z/proportion/chi-square/ANOVA/"
                   "Mann-Whitney/Wilcoxon tests, CIs, effect sizes, sample size"),
    "timeseries": (core.timeseries, "Deltas, % changes, rolling stats, EMA, "
                   "CAGR, forecasts, autocorrelation, index rebasing"),
    "bayes": (core.bayes, "Bayes theorem, posterior odds, Beta-binomial, "
              "Bayes factor, naive Bayes"),
    "algebra": (algebra_mod.algebra, "Polynomial simplify/factor/solve, "
                "systems, determinant/inverse/rank, compose, derivative/integral"),
    "dates": (dates_mod.dates, "ISO date/datetime diff/add, business days "
              "with holidays, age, weekday, duration; no hidden today/now"),
    "units": (units_mod.units, "Unit conversion: length/mass/volume/area/"
              "speed/time/data/energy/pressure/temperature"),
    "currency": (units_mod.currency, "Currency convert at caller-supplied "
                 "rate (never fetched), format, exact-cent split, compound, "
                 "loan, NPV, IRR"),
    "compare": (compare_mod.compare, "Diffs/ratio/fold change, proportion/"
                "odds/risk/rate/correlation CIs, Fisher exact, Theil-Sen and "
                "weighted regression"),
    "physics": (_physics, "General physics equations (SI): kinematics/projectile, "
                "dynamics, energy/momentum/collisions, rotation, gravitation/orbits, "
                "fluids, SHM, thermo, waves, optics, electricity/magnetism, AC circuits"),
    "quantum_astro": (quantum_astro_mod.quantum_astro,
                      "Quantum basics (photon, de Broglie, uncertainty, Bohr, blackbody, "
                      "photoelectric, Compton), relativity, astronomy (Kepler, magnitudes, "
                      "parallax, Hubble, Schwarzschild, Roche/Hill); CODATA constants"),
    "advanced_math": (advanced_mod.advanced_math,
                      "Numeric calculus (derivative/integral/root/extrema/limit/Taylor/"
                      "series/ODE RK4 on expressions), vectors, complex, geometry/trig, "
                      "eigenvalues, interpolation; approximations labelled with error"),
    "compsci": (compsci_mod.compsci,
                "Computer science: Big-O, bases/bits, Shannon entropy, hash collisions, "
                "Amdahl, Little's law, M/M/1, latency/bandwidth, RAID, CRC/Hamming, "
                "CIDR subnets, float epsilon/ULP, graphs, cache AMAT, availability"),
    "exact": (exact_mod.exact, "Exact arithmetic: Decimal/Fraction, bigint combinatorics/modular, primality/factorization, arbitrary-precision evaluation, radicals"),
    "chemistry": (chemistry_mod.chemistry, "Chemistry: formula/molar mass/composition, stoichiometry, molarity/dilution, pH, equilibrium, Nernst, decay"),
    "signal": (signal_opt_mod.signal, "Signal processing: DFT/FFT, windows, PSD, convolution/correlation, smoothing, peaks, FIR"),
    "optimization": (signal_opt_mod.optimization, "Optimization/fitting: Nelder-Mead, bounded/gradient, nonlinear least squares, linear programming"),
    "plot": (plotting_mod.plot, "Deterministic SVG line/scatter/bar/histogram/function plots with underlying data and spec"),
    "symbolic": (symbolic_mod.symbolic_math, "Optional SymPy symbolic math (simplify/factor/solve/diff/integrate/limit/series/LaTeX); honest unavailable without extra, AST allowlist, isolated timeout"),
    "board_template": (board_mod.board_template,
                       "Board-stat SQL template + exact board-query command"),
    "board_stats": (board_mod.board_stats,
                    "Verbatim board counts/percents/deltas; sums must reconcile"),
    "format_number": (lambda value, digits=2, rounding="half_even",
                      thousands=False, percent=False: {
                          "result": core.fmt(core.num(value), digits, rounding,
                                             thousands, percent),
                          "formatted": core.fmt(core.num(value), digits,
                                                rounding, thousands, percent)},
                      "Deterministic number formatting"),
}

# Schemas are generated from each tool function's signature so
# tools/list always matches the callable surface. Types stay
# permissive (the core validates types/ranges and fails loud), and
# additionalProperties stays open so new optional args don't need a
# schema bump to be callable.
def _schema(fn):
    props, required = {}, []
    for name, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        props[name] = {}
        if param.default is param.empty:
            required.append(name)
    schema = {"type": "object", "properties": props,
              "additionalProperties": True}
    if required:
        schema["required"] = required
    return schema


SCHEMAS = {name: _schema(fn) for name, (fn, _) in TOOLS.items()}


def _positive_int_env(name, default):
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


def _positive_float_env(name, default):
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name} must be a finite positive number")
    return value


_SEMAPHORE = threading.BoundedSemaphore(_positive_int_env("STATS_MCP_CONCURRENCY", 8))
_MAX_CONNECTIONS = _positive_int_env("STATS_MCP_MAX_CONNECTIONS", 32)
_WORKER_TIMEOUT = _positive_float_env("STATS_MCP_TIMEOUT_SEC", 35)
_WORKER_MEMORY_MB = _positive_int_env("STATS_MCP_MEMORY_MB", 512)

def _check_input(v, depth=0):
    if depth > 12: raise core.StatsError("input nesting too deep")
    if isinstance(v, str) and len(v) > 20000: raise core.StatsError("string too long")
    if isinstance(v, (list, tuple)):
        if len(v) > 10000: raise core.StatsError("array too large")
        for x in v: _check_input(x, depth+1)
    elif isinstance(v, dict):
        if len(v) > 1000: raise core.StatsError("object too large")
        for k, x in v.items(): _check_input(k, depth+1); _check_input(x, depth+1)
    elif isinstance(v, int) and abs(v).bit_length() > 20000:
        raise core.StatsError("integer too large")

def _worker(name, args, q):
    try:
        mb = _WORKER_MEMORY_MB * 1024 * 1024
        if resource is not None:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mb, mb))
            except (OSError, ValueError):
                # Some Unix platforms impose an immutable/raised hard limit.
                # The process timeout and input caps still apply there.
                pass
        q.put((True, TOOLS[name][0](**(args or {}))))
    except BaseException as e:
        q.put((False, f"{type(e).__name__}: {e}"[:500]))

def call_tool(name, args):
    if name not in TOOLS:
        raise core.StatsError(f"unknown tool {name}; tools: {sorted(TOOLS)}")
    _check_input(args or {})
    timeout = _WORKER_TIMEOUT
    if not _SEMAPHORE.acquire(timeout=timeout):
        raise core.StatsError("server busy: concurrency limit")
    try:
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue(1)
        proc = ctx.Process(target=_worker, args=(name, args or {}, q), daemon=True)
        try:
            proc.start()
            proc.join(timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                raise core.StatsError(f"tool timed out after {timeout:g}s")
            ok, result = q.get(timeout=1)
        except core.StatsError:
            raise
        except Exception as exc:
            raise core.StatsError("tool worker exited without result") from exc
        finally:
            if proc.pid is not None:
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                proc.close()
            q.close()
            q.join_thread()
        if not ok: raise core.StatsError(result)
        if len(json.dumps(result, default=str)) > 2_000_000:
            raise core.StatsError("result too large")
        return result
    finally:
        _SEMAPHORE.release()


def handle_rpc(body):
    if not isinstance(body, dict):
        return 200, {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32600, "message": "Invalid Request"}}
    method, mid, params = body.get("method"), body.get("id"), body.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return 200, {"jsonrpc": "2.0", "id": mid,
                     "error": {"code": -32602, "message": "Invalid params"}}
    if isinstance(method, str) and method.startswith("notifications/"):
        return 202, {}
    def ok(result):
        return 200, {"jsonrpc": "2.0", "id": mid, "result": result}
    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion", "2025-03-26"),
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "stats-mcp", "version": "1.3.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{"name": n, "description": d,
                              "inputSchema": SCHEMAS[n]}
                             for n, (_, d) in sorted(TOOLS.items())]})
    if method == "tools/call":
        try:
            result = call_tool(params.get("name"), params.get("arguments"))
            return ok({"content": [{"type": "text",
                                    "text": json.dumps(result)}],
                       "structuredContent": result, "isError": False})
        except Exception as e:  # StatsError + bad-arg TypeErrors alike
            return ok({"content": [{"type": "text", "text": str(e)[:500]}],
                       "isError": True})
    return 200, {"jsonrpc": "2.0", "id": mid,
                 "error": {"code": -32601, "message": str(method)}}


def load_tokens():
    path = os.environ.get("STATS_MCP_TOKENS_FILE")
    if not path:
        return {}
    with open(path) as fh:
        tokens = json.load(fh)
    if not isinstance(tokens, dict) or not tokens:
        raise RuntimeError("token file must contain a non-empty client object")
    if any(not isinstance(client, str) or not isinstance(value, dict)
           or not isinstance(value.get("token"), str) or not value["token"]
           for client, value in tokens.items()):
        raise RuntimeError("each token client must have a non-empty string token")
    return tokens


TOKENS = load_tokens()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authed(self):
        if not TOKENS:
            return True
        auth = self.headers.get("Authorization", "")
        matched = False
        for value in TOKENS.values():
            matched |= hmac.compare_digest(auth, "Bearer " + value["token"])
        return matched

    def do_GET(self):
        if urlparse(self.path).path == "/healthz":
            return self.reply(200, {"ok": True, "service": "stats-mcp",
                                    "tools": sorted(TOOLS),
                                    "auth": bool(TOKENS)})
        self.reply(404, {"error": "POST /mcp or /v1/tools/<name>"})

    def do_POST(self):
        try:
            if not self.authed():
                return self.reply(401, {"error": "bad agent token"})
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or not raw_length.isdecimal():
                return self.reply(400, {"error": "valid Content-Length required"})
            n = int(raw_length)
            if len(raw_length) > 7 or n > 1_000_000:
                return self.reply(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(n))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self.reply(400, {"error": "invalid JSON body"})
            if not isinstance(body, dict):
                return self.reply(400, {"error": "JSON body must be an object"})
            if self.path.startswith("/v1/tools/"):
                try:
                    return self.reply(200, call_tool(
                        self.path.split("/")[-1], body))
                except Exception as e:
                    return self.reply(400, {"error": str(e)[:500]})
            if self.path.rstrip("/") in ("/mcp", ""):
                code, obj = handle_rpc(body)
                return self.reply(code, obj)
            self.reply(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            self.reply(500, {"error": str(e)[:300]})

    do_PUT = do_DELETE = do_PATCH = lambda s: s.reply(405, {"error": "read-only"})  # noqa: E731


def stdio():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32700, "message": "Parse error"}}),
                  flush=True)
            continue
        _, obj = handle_rpc(body)
        if obj:
            print(json.dumps(obj), flush=True)


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        stdio()
    else:
        port = int(os.environ.get("PORT", "8080"))
        host = os.environ.get("STATS_MCP_HOST", "127.0.0.1")
        print(f"stats-mcp :{port} auth={bool(TOKENS)}", flush=True)
        class BoundedHTTPServer(ThreadingHTTPServer):
            request_queue_size = _MAX_CONNECTIONS
            daemon_threads = True

            def __init__(self, *args, **kwargs):
                self._connections = threading.BoundedSemaphore(_MAX_CONNECTIONS)
                super().__init__(*args, **kwargs)

            def process_request(self, request, client_address):
                self._connections.acquire()
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    self._connections.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self._connections.release()

        BoundedHTTPServer((host, port), Handler).serve_forever()
