#!/usr/bin/env python3
"""Deploy stats-mcp demo (mcp.ncdlabs.com upstream) from CI.

Push to main -> tests -> this script: versioned ConfigMap
stats-demo-code-<sha12> -> staging smoke -> prod same ConfigMap.
Direct k8s API (stdlib only, no kubectl download -- dl.k8s.io from
runners is minutes-slow). Kubeconfig from KUBECONFIG env (Actions
secret, SA scoped to mcp-demo namespace). Rollback: patch deployment
volume back to previous stats-demo-code-<sha12> (last 3 kept).
"""
import base64, glob, json, math, os, re, ssl, sys, tempfile, time, urllib.request

NS = "mcp-demo"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def runtime_files(root=ROOT):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "*.py"))
                  if not os.path.basename(p).startswith("test_"))

def cm_name(sha):
    return f"stats-demo-code-{sha[:12]}"

class K8s:
    def __init__(self, kubeconfig):
        text = open(kubeconfig, encoding="utf-8").read()
        self.server = re.search(r"server:\s*([^\s,}\]]+)", text).group(1).rstrip("/")
        self.token = re.search(r"token:\s*([^\s,}\]]+)", text).group(1)
        ca = re.search(r"certificate-authority-data:\s*([^\s,}\]]+)", text)
        ctx = ssl.create_default_context()
        if ca:
            fd, path = tempfile.mkstemp()
            os.write(fd, base64.b64decode(ca.group(1))); os.close(fd)
            ctx.load_verify_locations(path); os.unlink(path)
        self.ctx = ctx

    def call(self, method, path, body=None, ctype="application/json"):
        req = urllib.request.Request(
            self.server + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}",
                     "Content-Type": ctype, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30, context=self.ctx) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"k8s {method} {path}: {e.code} {e.read()[:400]!r}")

def discovery_contract(server, env):
    """Use the same normalized profile for expected tools and pod config."""
    profile = server.load_config({
        "STATS_MCP_DISCOVERY_PROFILE": env.get("STATS_MCP_DISCOVERY_PROFILE", "canonical")
    }).discovery_profile
    tools = server.CANONICAL_TOOLS if profile == "canonical" else server.LEGACY_TOOLS
    return profile, frozenset(tools)


def smoke(base, expect_version, expect_tools):
    def post(payload):
        req = urllib.request.Request(base + "/mcp",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as response:
            reply = json.load(response)
        if (not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0"
                or reply.get("id") != payload["id"] or "error" in reply
                or not isinstance(reply.get("result"), dict)):
            raise SystemExit(f"invalid smoke response to {payload['method']}")
        return reply["result"]

    init = post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    info = init.get("serverInfo")
    if not isinstance(info, dict) or info.get("version") != expect_version:
        raise SystemExit(f"smoke version mismatch: expected {expect_version}, got {info!r}")
    listing = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = listing.get("tools")
    if not isinstance(tools, list) or any(not isinstance(item, dict) or
            not isinstance(item.get("name"), str) for item in tools):
        raise SystemExit("smoke tools/list returned invalid entries")
    names = [item["name"] for item in tools]
    actual, expected = set(names), set(expect_tools)
    if len(names) != len(expected) or actual != expected:
        raise SystemExit(f"smoke tools/list mismatch: expected {len(expected)} tools, "
                         f"got {len(names)}; missing={sorted(expected - actual)}, "
                         f"unexpected={sorted(actual - expected)}, "
                         f"duplicates={len(names) - len(actual)}")

    def calculate(mid, name, arguments):
        calc = post({"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params":
                     {"name": name, "arguments": arguments}})
        content = calc.get("structuredContent")
        raw = content.get("result") if isinstance(content, dict) else None
        if (calc.get("isError") is not False or not isinstance(content, dict)
                or isinstance(raw, bool) or not isinstance(raw, (int, float))
                or not math.isclose(raw, 269 / 425 * 100, rel_tol=1e-12)
                or content.get("formatted") != "63.3"):
            raise SystemExit(f"smoke calculation failed for {name}")

    arguments = {"expression": "269/425*100", "digits": 1}
    # Verify an actual discoverable tool, and on the canonical profile verify
    # that legacy direct calls remain compatible too.
    if "math" in expected:
        calculate(3, "math", {"tool": "evaluate", **arguments})
        calculate(4, "evaluate", arguments)
    else:
        calculate(3, "evaluate", arguments)
    print(f"smoke {base}: version={expect_version} tools={len(names)} calc_ok=True")

def patch_deploy(k, deploy, cm, sha, profile):
    patch = {"spec": {"template": {
        "metadata": {"annotations": {"stats-mcp/sha": sha}},
        "spec": {"volumes": [{"name": "code", "configMap": {"name": cm}}],
                 "containers": [{"name": "stats-demo", "env": [
                     {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
                     {"name": "STATS_MCP_HOST", "value": "0.0.0.0"},
                     {"name": "STATS_MCP_ALLOW_UNAUTHENTICATED", "value": "1"},
                     {"name": "STATS_MCP_DISCOVERY_PROFILE", "value": profile}]}]}}}}
    k.call("PATCH", f"/apis/apps/v1/namespaces/{NS}/deployments/{deploy}",
           patch, "application/strategic-merge-patch+json")
    deadline = time.time() + 240
    while time.time() < deadline:
        d = k.call("GET", f"/apis/apps/v1/namespaces/{NS}/deployments/{deploy}")
        st, spec = d.get("status", {}), d["spec"]
        if (st.get("observedGeneration", 0) >= d["metadata"]["generation"]
                and st.get("updatedReplicas", 0) == spec["replicas"]
                and st.get("readyReplicas", 0) == spec["replicas"]
                and st.get("unavailableReplicas", 0) == 0):
            print(f"rollout {deploy}: ready {spec['replicas']}/{spec['replicas']}")
            return
        time.sleep(5)
    raise SystemExit(f"rollout {deploy} timed out")

def main():
    sha = os.environ.get("GITHUB_SHA") or os.popen(
        f"git -C {ROOT} rev-parse HEAD").read().strip()
    sys.path.insert(0, ROOT)
    import server
    profile, expected_tools = discovery_contract(server, os.environ)
    k = K8s(os.environ["KUBECONFIG"])
    cm = cm_name(sha)
    data = {f: open(os.path.join(ROOT, f), encoding="utf-8").read()
            for f in runtime_files()}
    manifest = {"apiVersion": "v1", "kind": "ConfigMap",
                "metadata": {"name": cm, "namespace": NS,
                             "labels": {"app": "stats-demo-code"}},
                "data": data}
    k.call("PATCH", f"/api/v1/namespaces/{NS}/configmaps/{cm}"
           "?fieldManager=stats-deploy&force=true",
           manifest, "application/apply-patch+yaml")
    print(f"applied {cm} ({len(data)} files)")
    patch_deploy(k, "stats-demo-staging", cm, sha, profile)
    smoke(f"http://stats-demo-staging.{NS}.svc.cluster.local:8080",
          server.VERSION, expected_tools)
    patch_deploy(k, "stats-demo", cm, sha, profile)
    out = k.call("GET", f"/api/v1/namespaces/{NS}/configmaps"
                 "?labelSelector=app%3Dstats-demo-code")
    items = sorted(out["items"], key=lambda c: c["metadata"]["creationTimestamp"])
    for old in items[:-3]:
        name = old["metadata"]["name"]
        if name != cm:
            k.call("DELETE", f"/api/v1/namespaces/{NS}/configmaps/{name}")
            print(f"pruned {name}")
    print(f"deployed {server.VERSION} sha={sha[:12]} cm={cm}")

if __name__ == "__main__":
    main()
