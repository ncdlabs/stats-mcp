#!/usr/bin/env python3
"""Private CI: deploy only the latest published stable, protected-source release.

Release/registry lookup is unauthenticated; Kubernetes credentials are only
provided to the deploy job. Never execute release source with those credentials.
"""
import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'ncdlabs/stats-mcp'
GITHUB = f'https://api.github.com/repos/{REPO}'
REGISTRY = f'https://ghcr.io/v2/{REPO}'
IMAGE = f'ghcr.io/{REPO}'
NAMESPACE = NAME = 'stats-mcp'
TAG = re.compile(r'v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z')
SHA = re.compile(r'[0-9a-f]{40}\Z')
DIGEST = re.compile(r'sha256:[0-9a-f]{64}\Z')
ANNOTATION = 'stats-mcp.ncdlabs.com/'


class ReleaseError(RuntimeError):
    pass


def version_key(tag):
    match = TAG.fullmatch(tag)
    if not match:
        raise ReleaseError('expected a stable vX.Y.Z release tag')
    return tuple(map(int, match.groups()))


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def fetch(url, headers=None):
    req = urllib.request.Request(url, headers={'User-Agent': 'stats-mcp-release-deployer', **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read(), response.headers


def json_get(url, headers=None):
    return json.loads(fetch(url, headers)[0])


def digest_of(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def verified_blob(url, expected, headers):
    if not DIGEST.fullmatch(expected):
        raise ReleaseError('invalid OCI descriptor digest')
    body, _ = fetch(url, headers)
    if digest_of(body) != expected:
        raise ReleaseError('OCI descriptor content digest mismatch')
    return json.loads(body)


def release_commit(tag):
    # Fetch only the public release tag; do not checkout or execute it here.
    # The target must already be in our private, protected main history.
    version_key(tag)
    git('fetch', '--no-tags', f'https://github.com/{REPO}.git', f'refs/tags/{tag}')
    sha = git('rev-parse', 'FETCH_HEAD^{commit}')
    if not SHA.fullmatch(sha):
        raise ReleaseError('release tag does not identify a commit')
    result = subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', sha, 'HEAD'], check=False)
    if result.returncode:
        raise ReleaseError('published tag is not in private protected main history')
    version = tomllib.loads(git('show', f'{sha}:pyproject.toml'))['project']['version']
    if version != tag[1:]:
        raise ReleaseError('release tag and project version disagree')
    return sha


def verify_image(sha, version):
    # Resolve the commit-specific image, not mutable latest or version aliases.
    # Verify the index plus both actual image manifests and configs by hash.
    if not SHA.fullmatch(sha):
        raise ReleaseError('invalid commit SHA')
    token = json_get('https://ghcr.io/token?' + urllib.parse.urlencode({
        'service': 'ghcr.io', 'scope': f'repository:{REPO}:pull'})).get('token')
    if not token:
        raise ReleaseError('public registry did not issue a pull token')
    headers = {'Authorization': f'Bearer {token}', 'Accept': ', '.join((
        'application/vnd.oci.image.index.v1+json',
        'application/vnd.docker.distribution.manifest.list.v2+json',
        'application/vnd.oci.image.manifest.v1+json',
        'application/vnd.docker.distribution.manifest.v2+json'))}
    raw, response_headers = fetch(f'{REGISTRY}/manifests/sha-{sha[:7]}', headers)
    digest = digest_of(raw)
    if response_headers.get('Docker-Content-Digest', digest) != digest:
        raise ReleaseError('registry index content digest mismatch')
    index = json.loads(raw)
    manifests = {}
    for cpu in ('amd64', 'arm64'):
        rows = [m for m in index.get('manifests', []) if m.get('platform', {}).get('os') == 'linux'
                and m.get('platform', {}).get('architecture') == cpu]
        if len(rows) != 1:
            raise ReleaseError(f'expected one linux/{cpu} image')
        child = rows[0]['digest']
        manifest = verified_blob(f'{REGISTRY}/manifests/{child}', child, headers)
        conf = manifest['config']['digest']
        cfg = verified_blob(f'{REGISTRY}/blobs/{conf}', conf, headers)
        labels = cfg.get('config', {}).get('Labels', {})
        if (cfg.get('os') != 'linux' or cfg.get('architecture') != cpu
                or labels.get('org.opencontainers.image.revision') != sha
                or labels.get('org.opencontainers.image.version') != version
                or labels.get('org.opencontainers.image.source') != f'https://github.com/{REPO}'):
            raise ReleaseError(f'linux/{cpu} image does not match exact release provenance')
        manifests[cpu] = child
    return digest, manifests


def resolve():
    try:
        release = json_get(f'{GITHUB}/releases/latest', {'Accept': 'application/vnd.github+json'})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return None  # no published stable release, including draft-only repositories
        raise
    if release.get('draft') is not False or release.get('prerelease') is not False or not release.get('published_at'):
        raise ReleaseError('release is not published and stable')
    tag = release['tag_name']
    sha = release_commit(tag)
    digest, manifests = verify_image(sha, tag[1:])
    return {'tag': tag, 'sha': sha, 'digest': digest, 'manifests': manifests}


def kubectl(*args, body=None, timeout=90):
    # Never print command arguments, kubeconfig, credentials, payloads or raw
    # stdout/stderr on errors; they can contain environment/secret details.
    cmd = ['kubectl', '--namespace', NAMESPACE, *args]
    result = subprocess.run(cmd, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=timeout, check=False)
    if result.returncode:
        raise ReleaseError(f'kubectl {args[0]} failed (exit {result.returncode})')
    return result.stdout


def verify_context():
    cfg = json.loads(kubectl('config', 'view', '--minify', '-o', 'json'))
    contexts, clusters = cfg.get('contexts', []), cfg.get('clusters', [])
    if (cfg.get('current-context') != 'stats-mcp-release' or len(contexts) != 1
            or contexts[0].get('context', {}).get('namespace') != NAMESPACE or len(clusters) != 1):
        raise ReleaseError('expected dedicated stats-mcp-release Kubernetes context')
    cluster = clusters[0]['cluster']
    if not cluster.get('server', '').startswith('https://') or cluster.get('insecure-skip-tls-verify'):
        raise ReleaseError('Kubernetes context must use verified HTTPS')


def deployment():
    return json.loads(kubectl('get', 'deployment', NAME, '-o', 'json'))


def ready(d):
    spec, status = d['spec'], d.get('status', {})
    replicas = spec.get('replicas', 0)
    return (replicas >= 2 and status.get('observedGeneration', 0) >= d['metadata']['generation']
            and status.get('updatedReplicas', 0) == replicas and status.get('readyReplicas', 0) == replicas
            and status.get('availableReplicas', 0) == replicas and status.get('unavailableReplicas', 0) == 0)


def container(template):
    matches = [c for c in template['spec']['containers'] if c['name'] == NAME]
    if len(matches) != 1:
        raise ReleaseError('expected one Stats MCP container')
    return matches[0]


def normalize_seccomp(template):
    """Make the existing pod RuntimeDefault policy explicit at container level.

    Cluster admission may inject this identical policy on a rollout. Accept no
    other template mutation; apply and rollback both use the effective policy.
    """
    if template['spec'].get('securityContext', {}).get('seccompProfile') == {'type': 'RuntimeDefault'}:
        container(template).setdefault('securityContext', {}).setdefault('seccompProfile', {'type': 'RuntimeDefault'})
    return template


def desired_template(d, candidate):
    spec = d['spec']
    if d['metadata']['name'] != NAME or d['metadata']['namespace'] != NAMESPACE:
        raise ReleaseError('unexpected deployment destination')
    strategy = spec.get('strategy', {})
    if (not ready(d) or strategy.get('type') != 'RollingUpdate'
            or strategy.get('rollingUpdate', {}).get('maxUnavailable') not in (0, '0', '0%')):
        raise ReleaseError('refusing to deploy without two healthy replicas and zero-unavailable rollout')
    template = copy.deepcopy(spec['template'])
    c = container(template)
    annotations = template['metadata'].setdefault('annotations', {})
    tag = candidate['tag']
    image = f'{IMAGE}@{candidate["digest"]}'
    active = annotations.get(ANNOTATION + 'release')
    if active:
        if version_key(tag) < version_key(active):
            raise ReleaseError('refusing an older release')
        if tag == active:
            if annotations.get(ANNOTATION + 'sha') != candidate['sha'] or c['image'] != image:
                raise ReleaseError('same release has a different commit or image digest')
            return None
    # One-time migration from the exact existing legacy ConfigMap mount. No
    # deletion: the complete original template and code ConfigMap remain rollback.
    volumes = template['spec'].get('volumes', [])
    mounts = c.get('volumeMounts', [])
    code = [v for v in volumes if v['name'] == 'code']
    code_mount = [m for m in mounts if m['name'] == 'code']
    if not active and not (code and code_mount):
        raise ReleaseError('unmanaged deployment is not the expected legacy ConfigMap install')
    if code or code_mount:
        if (active or len(code) != 1 or code[0].get('configMap', {}).get('name') != 'stats-mcp-code'
                or len(code_mount) != 1 or code_mount[0].get('mountPath') != '/app'):
            raise ReleaseError('unexpected legacy code mount; refusing to remove it')
        template['spec']['volumes'] = [v for v in volumes if v['name'] != 'code']
        c['volumeMounts'] = [m for m in mounts if m['name'] != 'code']
    env = c.setdefault('env', [])
    env_map = {e['name']: e for e in env}
    if (not env_map.get('STATS_MCP_TOKENS_FILE', {}).get('value', '').startswith('/secrets/')
            or not any(m['name'] == 'secrets' and m.get('mountPath') == '/secrets' and m.get('readOnly') for m in mounts)
            or not any(v['name'] == 'secrets' and v.get('secret', {}).get('secretName') == 'stats-mcp-agent' for v in volumes)
            or 'STATS_MCP_ALLOW_UNAUTHENTICATED' in env_map):
        raise ReleaseError('expected existing authenticated token mount, no unauthenticated override')
    for name, value in [('STATS_MCP_HOST', '0.0.0.0'), ('PYTHONDONTWRITEBYTECODE', '1')]:
        if name in env_map and env_map[name].get('value') != value:
            raise ReleaseError(f'conflicting existing {name}; refusing to overwrite')
        if name not in env_map:
            env.append({'name': name, 'value': value})
    c['image'] = image
    annotations[ANNOTATION + 'release'] = tag
    annotations[ANNOTATION + 'sha'] = candidate['sha']
    return normalize_seccomp(template)


def patch_template(current, template, failure=None, *, dry_run=False):
    patch = [{'op': 'test', 'path': '/metadata/resourceVersion', 'value': current['metadata']['resourceVersion']},
             {'op': 'replace', 'path': '/spec/template', 'value': template}]
    if failure is not None:
        annotations = dict(current['metadata'].get('annotations', {}))
        annotations[ANNOTATION + 'failed-release'] = failure
        patch.append({'op': 'add', 'path': '/metadata/annotations', 'value': annotations})
    args = ['patch', 'deployment', NAME, '--type=json', '--patch-file=/dev/stdin']
    if dry_run:
        args += ['--dry-run=server', '-o', 'json']
    result = kubectl(*args, body=json.dumps(patch))
    if dry_run and json.loads(result)['spec']['template'] != template:
        raise ReleaseError('server dry-run would modify additional pod template fields')


def wait_ready(template, timeout=420):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        d = deployment()
        if d['spec']['template'] != template:
            raise ReleaseError('deployment template changed concurrently')
        if ready(d):
            return d
        time.sleep(5)
    raise ReleaseError('deployment did not become fully ready before timeout')


def smoke_pods(candidate, replicas):
    pods = json.loads(kubectl('get', 'pods', '-l', 'app=stats-mcp', '-o', 'json'))['items']
    pods = [p for p in pods if not p['metadata'].get('deletionTimestamp')]
    if len(pods) != replicas:
        raise ReleaseError('unexpected active pod count')
    allowed = {candidate['digest'], *candidate['manifests'].values()}
    expected_image = f'{IMAGE}@{candidate["digest"]}'
    for pod in pods:
        states = [s for s in pod['status'].get('containerStatuses', []) if s['name'] == NAME]
        if (len(states) != 1 or not states[0]['ready']
                or states[0]['imageID'].split('@')[-1] not in allowed
                or container({'spec': pod['spec']})['image'] != expected_image):
            raise ReleaseError('pod does not run the verified release digest')
        # Existing token file is read *inside this pod*, never returned to CI.
        # Actual HTTP health, negative auth, discovery, version and calculation.
        kubectl('exec', '-i', pod['metadata']['name'], '-c', NAME, '--', 'python3', '-', candidate['tag'][1:],
                body=(ROOT / 'scripts' / 'release_smoke.py').read_text(), timeout=90)
        print(f'authenticated release smoke passed: {pod["metadata"]["name"]}')


def deployment_plan(candidate, *, retry_failed=False):
    original = deployment()
    template = desired_template(original, candidate)
    marker = f'{candidate["tag"]}@{candidate["sha"]}@{candidate["digest"]}'
    if template is not None and original['metadata'].get('annotations', {}).get(ANNOTATION + 'failed-release') == marker and not retry_failed:
        raise ReleaseError('this exact release failed previously; manual retry required')
    return original, template, marker


def deploy(candidate, *, retry_failed=False):
    original, template, marker = deployment_plan(candidate, retry_failed=retry_failed)
    if template is None:
        print('exact release already deployed and healthy; no change')
        return
    previous = normalize_seccomp(copy.deepcopy(original['spec']['template']))
    patch_template(original, template, dry_run=True)
    # If the apply result was lost, inspect before assuming nothing changed.
    # Never rollback a concurrent writer's different template.
    try:
        patch_template(original, template)
    except (ReleaseError, subprocess.SubprocessError):
        if deployment()['spec']['template'] != template:
            raise
    try:
        d = wait_ready(template)
        smoke_pods(candidate, d['spec']['replicas'])
        wait_ready(template, timeout=30)
    except Exception:
        current = deployment()
        if current['spec']['template'] != template:
            raise ReleaseError('rollout failed with concurrent change; refusing to overwrite it') from None
        patch_template(current, previous, failure=marker, dry_run=True)
        patch_template(current, previous, failure=marker)
        wait_ready(previous)
        raise ReleaseError('release failed; prior template restored and ready') from None
    print(f'deployed {candidate["tag"]} {candidate["sha"]} {candidate["digest"]}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('resolve')
    r.add_argument('--output', required=True)
    for command in ('plan', 'deploy'):
        d = sub.add_parser(command)
        d.add_argument('--tag', required=True)
        d.add_argument('--sha', required=True)
        d.add_argument('--digest', required=True)
        d.add_argument('--retry-failed', action='store_true')
        if command == 'plan':
            d.add_argument('--output', required=True)
    args = p.parse_args()
    candidate = resolve()
    if args.command == 'resolve':
        with open(args.output, 'a', encoding='utf-8') as out:
            print(f'found={str(candidate is not None).lower()}', file=out)
            if candidate:
                for key in ('tag', 'sha', 'digest'):
                    print(f'{key}={candidate[key]}', file=out)
        print(f'verified {candidate["tag"]}' if candidate else 'no published stable release; no deployment')
    else:
        verify_context()
        if not candidate or any(candidate[k] != getattr(args, k) for k in ('tag', 'sha', 'digest')):
            raise ReleaseError('published release or image changed since verification; rerun required')
        if args.command == 'plan':
            _, template, _ = deployment_plan(candidate, retry_failed=args.retry_failed)
            with open(args.output, 'a', encoding='utf-8') as out:
                print(f'deploy={str(template is not None).lower()}', file=out)
            print('release needs deployment' if template is not None else 'exact release already deployed; no change')
        else:
            deploy(candidate, retry_failed=args.retry_failed)


if __name__ == '__main__':
    try:
        main()
    except (ReleaseError, urllib.error.URLError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        # Do not expose registry Authorization or kube credentials in diagnostics.
        print(f'release gate failed: {exc if isinstance(exc, ReleaseError) else type(exc).__name__}', file=sys.stderr)
        sys.exit(1)
