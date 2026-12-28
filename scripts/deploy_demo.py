#!/usr/bin/env python3
"""Deploy stats-mcp demo (mcp.ncdlabs.com upstream) from CI.

Push to main -> tests -> this script: versioned ConfigMap
stats-demo-code-<sha12> -> staging smoke -> prod same ConfigMap ->
live smoke. Rollback: patch deployment volume back to previous
stats-demo-code-<sha12> (last 3 kept), rollout status.
Stdlib + kubectl only. Kubeconfig comes from KUBECONFIG env (Actions
secret, SA scoped to mcp-demo namespace).
"""
import json, os, subprocess, sys, glob

NS = "mcp-demo"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def runtime_files(root=ROOT):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "*.py"))
                  if not os.path.basename(p).startswith("test_"))

def cm_name(sha):
    return f"stats-demo-code-{sha[:12]}"

def run(cmd, inp=None, check=True):
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True)
    if check and r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"failed: {' '.join(cmd[:4])}...")
    return r

def kubectl(*args, inp=None, check=True):
    return run(["kubectl", "-n", NS, *args], inp=inp, check=check)

SMOKE = r'''
import json, urllib.request
def post(payload):
    req = urllib.request.Request("http://127.0.0.1:8080/mcp",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=10))
init = post({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
ver = init["result"]["serverInfo"]["version"]
tools = post({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})
n = len(tools["result"]["tools"])
calc = post({"jsonrpc":"2.0","id":3,"method":"tools/call","params":
    {"name":"evaluate","arguments":{"expression":"269/425*100","digits":1}}})
text = json.dumps(calc)
assert "63.3" in text, text[:500]
print(json.dumps({"version": ver, "tools": n, "calc_ok": True}))
'''

def smoke(deploy, expect_version, expect_tools):
    pod = kubectl("get", "pods", "-l", f"app={deploy}",
                  "--field-selector=status.phase=Running",
                  "-o", "jsonpath={.items[0].metadata.name}").stdout.strip()
    out = kubectl("exec", pod, "--", "python3", "-c", SMOKE).stdout.strip()
    got = json.loads(out.splitlines()[-1])
    assert got["version"] == expect_version, got
    assert got["tools"] == expect_tools, got
    print(f"smoke {deploy}: {got}")
    return got

def patch_deploy(deploy, cm, sha):
    patch = {"spec": {"template": {
        "metadata": {"annotations": {"stats-mcp/sha": sha}},
        "spec": {"volumes": [{"name": "code", "configMap": {"name": cm}}],
                 "containers": [{"name": "stats-demo", "env": [
                     {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
                     {"name": "STATS_MCP_HOST", "value": "0.0.0.0"},
                     {"name": "STATS_MCP_ALLOW_UNAUTHENTICATED", "value": "1"}]}]}}}}
    kubectl("patch", "deployment", deploy, "--type=strategic",
            "-p", json.dumps(patch))
    kubectl("rollout", "status", f"deployment/{deploy}", "--timeout=180s")

def main():
    sha = os.environ.get("GITHUB_SHA") or run(
        ["git", "-C", ROOT, "rev-parse", "HEAD"]).stdout.strip()
    sys.path.insert(0, ROOT)
    import server
    cm = cm_name(sha)
    data = {f: open(os.path.join(ROOT, f), encoding="utf-8").read()
            for f in runtime_files()}
    manifest = {"apiVersion": "v1", "kind": "ConfigMap",
                "metadata": {"name": cm, "namespace": NS,
                             "labels": {"app": "stats-demo-code"}},
                "data": data}
    kubectl("apply", "--server-side", "--force-conflicts", "-f", "-", inp=json.dumps(manifest))  # client-side last-applied annotation exceeds 256KiB
    print(f"applied {cm} ({len(data)} files)")
    patch_deploy("stats-demo-staging", cm, sha)
    smoke("stats-demo-staging", server.VERSION, len(server.TOOLS))
    patch_deploy("stats-demo", cm, sha)
    smoke("stats-demo", server.VERSION, len(server.TOOLS))
    # prune old code ConfigMaps, keep newest 3 (rollback window)
    out = kubectl("get", "cm", "-l", "app=stats-demo-code",
                  "--sort-by=.metadata.creationTimestamp",
                  "-o", "jsonpath={.items[*].metadata.name}").stdout.split()
    for old in out[:-3]:
        if old != cm:
            kubectl("delete", "cm", old, "--ignore-not-found")
            print(f"pruned {old}")
    print(f"deployed {server.VERSION} sha={sha[:12]} cm={cm}")

if __name__ == "__main__":
    main()
