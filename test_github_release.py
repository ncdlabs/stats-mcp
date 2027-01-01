"""Offline regression tests for immutable GitHub release automation."""
import base64
import io
import os
import tempfile
import unittest
from unittest import mock
import urllib.error

from scripts import github_release as release


SHA = "0a6f56ef" + "0" * 32
OTHER_SHA = "1b7e67f0" + "0" * 32
VERSION = "2.0.0"
TAG = f"v{VERSION}"


def stable_release():
    return {"tag_name": TAG, "draft": False, "prerelease": False}


def tag_ref(sha=SHA):
    return {"object": {"type": "commit", "sha": sha}}


class FakeGitHub:
    def __init__(self, *, tag=None, existing_release=None, ci=None,
                 tagged_project_version=VERSION, contents_response=None):
        self.tag = tag
        self.existing_release = existing_release
        if contents_response is None:
            source = f'[project]\nversion = "{tagged_project_version}"\n'
            contents_response = {
                "type": "file",
                "path": "pyproject.toml",
                "encoding": "base64",
                "content": base64.b64encode(
                    source.encode("utf-8")).decode("ascii"),
            }
        self.contents_response = contents_response
        self.ci = ci or {
            "workflow_runs": [{
                "head_sha": SHA,
                "event": "push",
                "head_branch": "main",
                "path": release.CI_WORKFLOW,
                "run_number": 12,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "success",
            }]
        }
        self.calls = []
        self.created_release = None

    def optional(self, path):
        self.calls.append(("optional", path))
        if path == release._tag_path(TAG):
            return self.tag
        if path == f"/releases/tags/{TAG}":
            return self.existing_release
        return None

    def request(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        if path.startswith("/contents/pyproject.toml?"):
            return self.contents_response
        if path.startswith("/actions/workflows/ci.yml/runs?"):
            return self.ci
        if path == "/git/refs":
            self.tag = tag_ref(payload["sha"])
            return {}
        if path == "/releases":
            self.created_release = {
                **stable_release(),
                "body": payload["body"],
                "name": payload["name"],
            }
            self.existing_release = self.created_release
            return self.created_release
        raise AssertionError(f"unexpected API call: {method} {path}")


class GitHubReleaseTest(unittest.TestCase):
    def test_metadata_uses_version_changelog_and_pypi_link(self):
        version, notes = release.release_metadata()
        self.assertEqual(version, VERSION)
        self.assertIn("Breaking discovery change", notes)
        self.assertIn(f"https://pypi.org/project/stats-mcp/{VERSION}/", notes)

    def test_happy_path_creates_exact_tag_and_release_after_ci(self):
        github = FakeGitHub()
        result = release.create_or_verify_release(
            github, VERSION, "public notes", SHA, True)
        self.assertEqual(result, "created")
        self.assertEqual(github.tag, tag_ref(SHA))
        create = next(call for call in github.calls
                      if call[0] == "POST" and call[1] == "/releases")
        self.assertEqual(create[2]["tag_name"], TAG)
        self.assertEqual(create[2]["body"], "public notes")
        self.assertFalse(create[2]["draft"])
        self.assertFalse(create[2]["prerelease"])
        ci_index = next(i for i, call in enumerate(github.calls)
                        if call[0] == "GET"
                        and call[1].startswith("/actions/"))
        tag_index = next(i for i, call in enumerate(github.calls)
                         if call[0] == "POST" and call[1] == "/git/refs")
        self.assertLess(ci_index, tag_index)

    def test_duplicate_release_is_idempotent_but_checks_source(self):
        github = FakeGitHub(tag=tag_ref(), existing_release=stable_release())
        self.assertEqual(
            release.create_or_verify_release(
                github, VERSION, "ignored", SHA, True),
            "already-released")
        self.assertFalse(any(call[0] == "POST" for call in github.calls))
        self.assertTrue(any(
            call[0] == "GET" and call[1].startswith("/actions/workflows/")
            for call in github.calls))

    def test_existing_release_requires_successful_public_ci(self):
        failed_ci = {"workflow_runs": [{
            "head_sha": SHA,
            "event": "push",
            "head_branch": "main",
            "path": release.CI_WORKFLOW,
            "status": "completed",
            "conclusion": "failure",
        }]}
        github = FakeGitHub(
            tag=tag_ref(), existing_release=stable_release(), ci=failed_ci)
        with self.assertRaisesRegex(release.ReleaseError, "concluded"):
            release.create_or_verify_release(
                github, VERSION, "", SHA, True)
        self.assertFalse(any(call[0] == "POST" for call in github.calls))

    def test_partial_attempt_with_exact_tag_can_recover(self):
        github = FakeGitHub(tag=tag_ref())
        self.assertEqual(
            release.create_or_verify_release(
                github, VERSION, "public notes", SHA, True),
            "created")
        self.assertFalse(any(call[0] == "POST" and call[1] == "/git/refs"
                             for call in github.calls))
        self.assertTrue(any(call[0] == "POST" and call[1] == "/releases"
                            for call in github.calls))

    def test_existing_pypi_version_requires_stable_release_and_never_tags(self):
        github = FakeGitHub(tag=tag_ref(), existing_release=stable_release())
        self.assertEqual(
            release.create_or_verify_release(
                github, VERSION, "", OTHER_SHA, False),
            "verified-existing")
        self.assertFalse(any(call[0] == "POST" for call in github.calls))
        contents_call = next(
            call for call in github.calls
            if call[0] == "GET"
            and call[1].startswith("/contents/pyproject.toml?"))
        self.assertIn(f"ref={SHA}", contents_call[1])

        missing = FakeGitHub()
        with self.assertRaisesRegex(release.ReleaseError, "already on PyPI"):
            release.create_or_verify_release(
                missing, VERSION, "", SHA, False)
        self.assertFalse(any(call[0] == "POST" for call in missing.calls))

    def test_pypi_noop_rejects_tag_with_wrong_or_unverifiable_version(self):
        wrong_version = FakeGitHub(
            tag=tag_ref(), existing_release=stable_release(),
            tagged_project_version="1.9.9")
        with self.assertRaisesRegex(release.ReleaseError, "declares version"):
            release.create_or_verify_release(
                wrong_version, VERSION, "", OTHER_SHA, False)

        malformed_contents = FakeGitHub(
            tag=tag_ref(), existing_release=stable_release(),
            contents_response={"type": "file", "path": "pyproject.toml"})
        with self.assertRaisesRegex(release.ReleaseError, "could not verify"):
            release.create_or_verify_release(
                malformed_contents, VERSION, "", OTHER_SHA, False)

    def test_existing_tag_mismatch_fails_without_retagging(self):
        github = FakeGitHub(tag=tag_ref(OTHER_SHA))
        with self.assertRaisesRegex(release.ReleaseError, "different source"):
            release.create_or_verify_release(
                github, VERSION, "", SHA, True)
        self.assertFalse(any(call[0] == "POST" for call in github.calls))

    def test_existing_release_with_mismatched_sha_fails_closed(self):
        github = FakeGitHub(
            tag=tag_ref(OTHER_SHA), existing_release=stable_release())
        with self.assertRaisesRegex(release.ReleaseError, "not expected source"):
            release.create_or_verify_release(
                github, VERSION, "", SHA, True)
        self.assertFalse(any(call[0] == "POST" for call in github.calls))

    def test_failed_skipped_or_cancelled_ci_is_rejected(self):
        for conclusion in ("failure", "skipped", "cancelled"):
            with self.subTest(conclusion=conclusion):
                github = FakeGitHub(ci={"workflow_runs": [{
                    "head_sha": SHA,
                    "event": "push",
                    "head_branch": "main",
                    "path": release.CI_WORKFLOW,
                    "run_number": 1,
                    "run_attempt": 1,
                    "status": "completed",
                    "conclusion": conclusion,
                }]})
                with self.assertRaisesRegex(
                        release.ReleaseError, "concluded"):
                    release.create_or_verify_release(
                        github, VERSION, "", SHA, True)
                self.assertFalse(any(call[0] == "POST" for call in github.calls))

    def test_ci_wait_is_bounded_and_requires_exact_main_push(self):
        self.assertEqual(release.CI_WAIT_SECONDS, 1800)
        github = FakeGitHub(ci={"workflow_runs": []})
        now = [0]

        def clock():
            return now[0]

        def sleep(seconds):
            now[0] += seconds

        with self.assertRaisesRegex(release.ReleaseError, "timed out"):
            release.wait_for_public_ci(
                github, SHA, timeout=30, interval=10,
                clock=clock, sleep=sleep)
        self.assertEqual(now[0], 30)

        wrong_source = FakeGitHub(ci={"workflow_runs": [{
            "head_sha": OTHER_SHA,
            "event": "push",
            "head_branch": "main",
            "path": release.CI_WORKFLOW,
            "status": "completed",
            "conclusion": "success",
        }]})
        with self.assertRaisesRegex(release.ReleaseError, "timed out"):
            release.wait_for_public_ci(
                wrong_source, SHA, timeout=0, interval=1,
                clock=lambda: 0, sleep=lambda _: None)

    def test_github_auth_errors_propagate(self):
        error = urllib.error.HTTPError(
            "https://api.github.com", 403, "forbidden", {},
            io.BytesIO(b"forbidden"))
        with mock.patch.object(
                release.urllib.request, "urlopen", side_effect=error):
            github = release.GitHub("mock-token", "owner/repo")
            with self.assertRaisesRegex(release.GitHubAPIError, "HTTP 403"):
                github.request("GET", "/releases/tags/v1.0.0")

    def test_entrypoint_rejects_non_main_and_pull_request_events(self):
        with mock.patch.dict(os.environ, {
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_REF": "refs/pull/1/merge",
        }, clear=True):
            with self.assertRaisesRegex(release.ReleaseError, "only"):
                release.main()

    def test_version_disagreement_fails(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("pyproject.toml", "server.json", "server.py",
                         "stats_mcp/__init__.py", "CHANGELOG.md"):
                source = os.path.join(os.getcwd(), name)
                target = os.path.join(root, name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(source, "rb") as src, open(target, "wb") as dst:
                    dst.write(src.read())
            with open(os.path.join(root, "server.json"), "r+",
                      encoding="utf-8") as stream:
                content = stream.read().replace('"2.0.0"', '"1.9.9"', 1)
                stream.seek(0)
                stream.write(content)
                stream.truncate()
            with self.assertRaisesRegex(release.ReleaseError, "do not agree"):
                release.release_metadata(root)


if __name__ == "__main__":
    unittest.main()
