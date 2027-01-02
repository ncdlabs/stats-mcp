"""Release deployer tests; mock only network/control-plane, no live writes."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location('deploy_release', ROOT / 'scripts/deploy_release.py')
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)
CANDIDATE = {'tag': 'v2.0.0', 'sha': 'a' * 40, 'digest': 'sha256:' + 'b' * 64,
             'manifests': {'amd64': 'sha256:' + 'c' * 64, 'arm64': 'sha256:' + 'd' * 64}}


def fixture():
    return {'metadata': {'name': 'stats-mcp', 'namespace': 'stats-mcp', 'resourceVersion': '123', 'generation': 4},
            'spec': {'replicas': 2, 'strategy': {'type': 'RollingUpdate', 'rollingUpdate': {'maxUnavailable': 0, 'maxSurge': 1}},
                     'template': {'metadata': {'labels': {'app': 'stats-mcp'}}, 'spec': {
                         'automountServiceAccountToken': False, 'securityContext': {'runAsNonRoot': True},
                         'volumes': [{'name': 'code', 'configMap': {'name': 'stats-mcp-code'}},
                                     {'name': 'secrets', 'secret': {'secretName': 'stats-mcp-agent'}}],
                         'containers': [{'name': 'stats-mcp', 'image': 'python:3.13-alpine',
                                         'command': ['python3', '/app/server.py'], 'securityContext': {'readOnlyRootFilesystem': True},
                                         'resources': {'requests': {'memory': '128Mi'}},
                                         'readinessProbe': {'httpGet': {'path': '/healthz', 'port': 8080}},
                                         'env': [{'name': 'STATS_MCP_TOKENS_FILE', 'value': '/secrets/tokens.json'},
                                                 {'name': 'STATS_MCP_BOARDS', 'value': 'fixture'}],
                                         'volumeMounts': [{'name': 'code', 'mountPath': '/app', 'readOnly': True},
                                                          {'name': 'secrets', 'mountPath': '/secrets', 'readOnly': True}]}]}}},
            'status': {'observedGeneration': 4, 'updatedReplicas': 2, 'readyReplicas': 2, 'availableReplicas': 2}}


class ReleaseTest(unittest.TestCase):
    def test_no_release_and_draft_fail_closed(self):
        with patch.object(dr, 'json_get', side_effect=urllib.error.HTTPError('https://fixture', 404, '', {}, None)):
            self.assertIsNone(dr.resolve())
        with patch.object(dr, 'json_get', return_value={'draft': True, 'prerelease': False, 'published_at': 'now'}):
            with self.assertRaises(dr.ReleaseError):
                dr.resolve()
        for tag in ('v2.0.0-rc1', '2.0.0', 'v2.00.0', 'v2.0.0; whoami'):
            with self.assertRaises(dr.ReleaseError):
                dr.version_key(tag)

    def test_exact_tag_reachable_and_version_match(self):
        with patch.object(dr, 'git', side_effect=['', CANDIDATE['sha'], '[project]\nversion="2.0.0"']), patch.object(dr.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)):
            self.assertEqual(dr.release_commit('v2.0.0'), CANDIDATE['sha'])
        with patch.object(dr, 'git', side_effect=['', CANDIDATE['sha']]), patch.object(dr.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)):
            with self.assertRaisesRegex(dr.ReleaseError, 'protected main'):
                dr.release_commit('v2.0.0')
        with patch.object(dr, 'git', side_effect=['', CANDIDATE['sha'], '[project]\nversion="2.0.1"']), patch.object(dr.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(dr.ReleaseError, 'disagree'):
                dr.release_commit('v2.0.0')

    def test_multiarch_manifest_verified_by_digest_and_labels(self):
        blobs = {}
        def blob(value):
            raw = json.dumps(value).encode()
            digest = dr.digest_of(raw)
            blobs[digest] = raw
            return digest
        def index(bad=None):
            rows = []
            for cpu in ('amd64', 'arm64'):
                cfg = blob({'os': 'linux', 'architecture': cpu, 'config': {'Labels': {
                    'org.opencontainers.image.version': '2.0.0',
                    'org.opencontainers.image.revision': 'e' * 40 if bad == cpu else CANDIDATE['sha'],
                    'org.opencontainers.image.source': f'https://github.com/{dr.REPO}'}}})
                child = blob({'config': {'digest': cfg}})
                rows.append({'digest': child, 'platform': {'os': 'linux', 'architecture': cpu}})
            return json.dumps({'manifests': rows}).encode()
        for bad in (None, 'arm64'):
            raw = index(bad)
            def fetch(url, headers=None):
                if '/token?' in url:
                    return b'{"token":"fixture"}', {}
                if '/manifests/sha-' in url:
                    return raw, {'Docker-Content-Digest': dr.digest_of(raw)}
                return blobs[url.rsplit('/', 1)[1]], {}
            with patch.object(dr, 'fetch', side_effect=fetch):
                if bad:
                    with self.assertRaisesRegex(dr.ReleaseError, 'provenance'):
                        dr.verify_image(CANDIDATE['sha'], '2.0.0')
                else:
                    digest, children = dr.verify_image(CANDIDATE['sha'], '2.0.0')
                    self.assertEqual(digest, dr.digest_of(raw))
                    self.assertEqual(set(children), {'amd64', 'arm64'})
        with patch.object(dr, 'fetch', return_value=(b'{}', {})):
            with self.assertRaisesRegex(dr.ReleaseError, 'content digest'):
                dr.verified_blob('https://fixture', 'sha256:' + 'f' * 64, {})

    def test_preserve_security_resources_secret_and_replicas(self):
        original = fixture()
        prior = copy.deepcopy(original)
        target = dr.desired_template(original, CANDIDATE)
        self.assertEqual(original, prior)
        self.assertEqual(dr.container(target)['image'], f'{dr.IMAGE}@{CANDIDATE["digest"]}')
        self.assertEqual(target['spec']['volumes'], [prior['spec']['template']['spec']['volumes'][1]])
        self.assertEqual(dr.container(target)['volumeMounts'], [dr.container(prior['spec']['template'])['volumeMounts'][1]])
        for key in ('resources', 'command', 'securityContext', 'readinessProbe'):
            self.assertEqual(dr.container(target)[key], dr.container(prior['spec']['template'])[key])
        self.assertEqual(target['spec']['securityContext'], prior['spec']['template']['spec']['securityContext'])
        self.assertFalse(target['spec']['automountServiceAccountToken'])
        self.assertEqual(dr.container(target)['env'][:2], dr.container(prior['spec']['template'])['env'])
        self.assertIn({'name': 'STATS_MCP_HOST', 'value': '0.0.0.0'}, dr.container(target)['env'])
        original['spec']['template'] = target
        self.assertIsNone(dr.desired_template(original, CANDIDATE))
        with self.assertRaisesRegex(dr.ReleaseError, 'different commit or image'):
            dr.desired_template(original, {**CANDIDATE, 'sha': 'e' * 40})
        with self.assertRaisesRegex(dr.ReleaseError, 'older release'):
            dr.desired_template(original, {**CANDIDATE, 'tag': 'v1.9.9'})

    def test_effective_runtime_default_preserved_explicitly(self):
        d = fixture()
        d['spec']['template']['spec']['securityContext']['seccompProfile'] = {'type': 'RuntimeDefault'}
        target = dr.desired_template(d, CANDIDATE)
        self.assertEqual(dr.container(target)['securityContext']['seccompProfile'], {'type': 'RuntimeDefault'})
        self.assertNotIn('seccompProfile', dr.container(d['spec']['template'])['securityContext'])

    def test_fail_closed_on_bad_live_state(self):
        for update in ('unready', 'maxUnavailable', 'wrong namespace', 'wrong code mount', 'auth off', 'unmanaged image'):
            d = fixture()
            if update == 'unready': d['status']['availableReplicas'] = 1
            if update == 'maxUnavailable': d['spec']['strategy']['rollingUpdate']['maxUnavailable'] = 1
            if update == 'wrong namespace': d['metadata']['namespace'] = 'other'
            if update == 'wrong code mount': d['spec']['template']['spec']['volumes'][0]['configMap']['name'] = 'other'
            if update == 'auth off': dr.container(d['spec']['template'])['env'].append({'name': 'STATS_MCP_ALLOW_UNAUTHENTICATED', 'value': '1'})
            if update == 'unmanaged image':
                d['spec']['template']['spec']['volumes'] = d['spec']['template']['spec']['volumes'][1:]
                dr.container(d['spec']['template'])['volumeMounts'] = dr.container(d['spec']['template'])['volumeMounts'][1:]
            with self.subTest(update=update), self.assertRaises(dr.ReleaseError):
                dr.desired_template(d, CANDIDATE)

    def test_smoke_failure_restores_template_and_blocks_exact_retry(self):
        old = fixture()
        updated = copy.deepcopy(old)
        updated['spec']['template'] = dr.desired_template(old, CANDIDATE)
        with patch.object(dr, 'deployment', side_effect=[old, updated]), patch.object(dr, 'patch_template') as apply, patch.object(dr, 'wait_ready', return_value=updated), patch.object(dr, 'smoke_pods', side_effect=dr.ReleaseError('smoke failed')):
            with self.assertRaisesRegex(dr.ReleaseError, 'prior template restored and ready'):
                dr.deploy(CANDIDATE)
            self.assertEqual(apply.call_count, 4)
            self.assertEqual(apply.call_args.args[1], old['spec']['template'])
            failed = apply.call_args.kwargs['failure']
        old['metadata']['annotations'] = {dr.ANNOTATION + 'failed-release': failed}
        with patch.object(dr, 'deployment', return_value=old):
            with self.assertRaisesRegex(dr.ReleaseError, 'manual retry'):
                dr.deployment_plan(CANDIDATE)
            self.assertIsNotNone(dr.deployment_plan(CANDIDATE, retry_failed=True)[1])

    def test_concurrent_change_never_overwritten_on_failure(self):
        old = fixture()
        different = copy.deepcopy(old)
        different['spec']['template']['metadata']['annotations'] = {'other-writer': 'true'}
        with patch.object(dr, 'deployment', side_effect=[old, different]), patch.object(dr, 'patch_template') as apply, patch.object(dr, 'wait_ready', side_effect=dr.ReleaseError('failed')):
            with self.assertRaisesRegex(dr.ReleaseError, 'concurrent change'):
                dr.deploy(CANDIDATE)
            self.assertEqual(apply.call_count, 2)

    def test_wrong_or_insecure_kubeconfig_rejected(self):
        config = {'current-context': 'stats-mcp-release', 'contexts': [{'context': {'namespace': 'stats-mcp'}}],
                  'clusters': [{'cluster': {'server': 'https://fixture.invalid'}}]}
        with patch.object(dr, 'kubectl', return_value=json.dumps(config)):
            dr.verify_context()
        config['clusters'][0]['cluster']['insecure-skip-tls-verify'] = True
        with patch.object(dr, 'kubectl', return_value=json.dumps(config)), self.assertRaisesRegex(dr.ReleaseError, 'HTTPS'):
            dr.verify_context()

    def test_patch_uses_resource_version_compare_and_swap(self):
        with patch.object(dr, 'kubectl') as kube:
            original = fixture()
            dr.patch_template(original, dr.desired_template(original, CANDIDATE))
            patch_body = json.loads(kube.call_args.kwargs['body'])
            self.assertEqual(patch_body[0], {'op': 'test', 'path': '/metadata/resourceVersion', 'value': '123'})
            self.assertEqual(patch_body[1]['path'], '/spec/template')

    def test_live_http_smoke_auth_and_discovery(self):
        # Actual loopback server under a synthetic token, no private APIs.
        import server
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = {**os.environ, 'STATS_MCP_HOST': '127.0.0.1', 'PORT': str(port), 'STATS_MCP_TOKEN': 'synthetic-release-test', 'PYTHONPATH': str(ROOT)}
        env.pop('STATS_MCP_TOKENS_FILE', None)
        env.pop('STATS_MCP_ALLOW_UNAUTHENTICATED', None)
        env.pop('STATS_MCP_DISCOVERY_PROFILE', None)
        with subprocess.Popen([sys.executable, str(ROOT / 'server.py')], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
            try:
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=.5): break
                    except urllib.error.URLError:
                        if proc.poll() is not None: self.fail('fixture exited')
                        time.sleep(.05)
                result = subprocess.run([sys.executable, str(ROOT / 'scripts/release_smoke.py'), server.VERSION], env=env, cwd=ROOT, timeout=30, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                bad = subprocess.run([sys.executable, str(ROOT / 'scripts/release_smoke.py'), '0.0.0'], env=env, cwd=ROOT, timeout=30, capture_output=True, text=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertNotIn('synthetic-release-test', bad.stderr)
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
