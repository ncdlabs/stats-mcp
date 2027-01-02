"""Run inside the authenticated Stats MCP pod; never print its token."""
import json
import math
import sys
import urllib.error
import urllib.request

sys.path.insert(0, '/app')
import server  # noqa: E402


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main(version):
    cfg = server.load_config()
    check(bool(cfg.tokens), 'no authentication configured')
    token = next(iter(cfg.tokens.values()))
    base = f'http://127.0.0.1:{cfg.port}'
    with urllib.request.urlopen(base + '/healthz', timeout=10) as response:
        health = json.load(response)
    check(health.get('ok') is True and health.get('auth') is True and health.get('version') == version, 'health/version/auth failed')

    def rpc(method, params, number, *, auth=True):
        headers = {'Content-Type': 'application/json'}
        if auth:
            headers['Authorization'] = 'Bearer ' + token
        request = urllib.request.Request(base + '/mcp', data=json.dumps({'jsonrpc': '2.0', 'id': number,
            'method': method, 'params': params}).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.load(response)
        check(data.get('id') == number and 'error' not in data and isinstance(data.get('result'), dict), 'invalid RPC response')
        return data['result']

    try:
        rpc('initialize', {}, 0, auth=False)
    except urllib.error.HTTPError as exc:
        check(exc.code == 401, 'anonymous request was not rejected with 401')
    else:
        raise RuntimeError('anonymous request accepted')
    info = rpc('initialize', {}, 1)['serverInfo']
    check(info['version'] == version, 'initialize version mismatch')
    listing = rpc('tools/list', {}, 2)['tools']
    expected = set(server.CANONICAL_TOOLS if cfg.discovery_profile == 'canonical' else server.LEGACY_TOOLS)
    names = [x['name'] for x in listing]
    check(len(names) == len(expected) and set(names) == expected, 'discovery mismatch')
    args = {'expression': '269/425*100', 'digits': 1}
    calls = [('evaluate', args)]
    if 'math' in expected:
        calls.append(('math', {'tool': 'evaluate', **args}))
    for number, (name, arguments) in enumerate(calls, 3):
        calc = rpc('tools/call', {'name': name, 'arguments': arguments}, number)
        result = calc['structuredContent']
        check(calc.get('isError') is False and math.isclose(result['result'], 269 / 425 * 100, rel_tol=1e-12)
              and result['formatted'] == '63.3', 'calculation failed')
    print('health, auth rejection, discovery, release version, and actual calculation passed')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception:
        # No tracebacks, headers, credential values or server body printed.
        sys.exit('Stats MCP authenticated smoke failed')
