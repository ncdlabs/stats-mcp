#!/usr/bin/env python3
"""Create an immutable GitHub Release after the exact source is published.

This is deliberately stdlib-only so it can also be exercised against mocked
GitHub API responses without credentials or network access.
"""
import base64
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request


API_ROOT = "https://api.github.com"
CI_WORKFLOW = ".github/workflows/ci.yml"
CI_WAIT_SECONDS = 1800
CI_POLL_SECONDS = 15
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


class ReleaseError(RuntimeError):
    """A fail-closed release validation or GitHub API error."""


class GitHubAPIError(ReleaseError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(f"GitHub API HTTP {status}: {message}")


class GitHub:
    def __init__(self, token, repository):
        if not token:
            raise ReleaseError("GITHUB_TOKEN is required")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository or ""):
            raise ReleaseError("GITHUB_REPOSITORY must be owner/repository")
        self.repository = repository
        self.base = f"{API_ROOT}/repos/{repository}"
        self.token = token

    def request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "stats-mcp-release",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", "replace")
            raise GitHubAPIError(exc.code, details or exc.reason) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ReleaseError(f"GitHub API request failed: {exc}") from exc
        if not body:
            return None
        try:
            return json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReleaseError(f"GitHub API returned invalid JSON for {path}") from exc

    def optional(self, path):
        try:
            return self.request("GET", path)
        except GitHubAPIError as exc:
            if exc.status == 404:
                return None
            raise


def release_metadata(root="."):
    with open(os.path.join(root, "pyproject.toml"), "rb") as stream:
        project = tomllib.load(stream)["project"]
    version = project["version"]
    if not VERSION_RE.fullmatch(version):
        raise ReleaseError(f"unsupported release version {version!r}")

    with open(os.path.join(root, "server.json"), encoding="utf-8") as stream:
        server_json = json.load(stream)
    if not isinstance(server_json, dict):
        raise ReleaseError("server.json must contain a JSON object")
    with open(os.path.join(root, "server.py"), encoding="utf-8") as stream:
        server_source = stream.read()
    with open(os.path.join(root, "stats_mcp", "__init__.py"),
              encoding="utf-8") as stream:
        package_source = stream.read()

    server_versions = re.findall(
        r'^VERSION = "([^"]+)"$', server_source, re.MULTILINE)
    package_versions = re.findall(
        r'^__version__ = "([^"]+)"$', package_source, re.MULTILINE)
    packages = server_json.get("packages")
    if (server_json.get("version") != version
            or not isinstance(packages, list)
            or not packages
            or not isinstance(packages[0], dict)
            or packages[0].get("version") != version
            or server_versions != [version]
            or package_versions != [version]):
        raise ReleaseError("project, server, and package versions do not agree")

    with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as stream:
        changelog = stream.read()
    section = re.search(
        rf"^## \[{re.escape(version)}\](?:\s+-[^\n]*)?\s*\n(.*?)(?=^## |\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    if not section or not section.group(1).strip():
        raise ReleaseError(f"CHANGELOG.md has no non-empty [{version}] section")
    notes = section.group(1).strip()
    notes += (
        f"\n\nInstall from PyPI: "
        f"https://pypi.org/project/{urllib.parse.quote(project['name'])}/{version}/"
    )
    return version, notes


def _tag_path(tag):
    return "/git/ref/tags/" + urllib.parse.quote(tag, safe="")


def tag_commit_sha(github, tag_ref):
    """Resolve lightweight or annotated tag refs to their commit SHA."""
    obj = tag_ref.get("object") or {}
    for _ in range(6):
        kind, sha = obj.get("type"), obj.get("sha")
        if not sha:
            raise ReleaseError("tag ref has no target SHA")
        if kind == "commit":
            return sha
        if kind != "tag":
            raise ReleaseError(f"tag resolves to unexpected Git object type {kind!r}")
        annotated = github.request("GET", f"/git/tags/{urllib.parse.quote(sha, safe='')}")
        obj = annotated.get("object") or {}
    raise ReleaseError("annotated tag nesting exceeds the safe limit")


def _stable_release(github, tag):
    release = github.optional(
        "/releases/tags/" + urllib.parse.quote(tag, safe=""))
    if release is None:
        return None
    if release.get("tag_name") != tag:
        raise ReleaseError("GitHub release tag does not match the requested version")
    if release.get("draft") is not False or release.get("prerelease") is not False:
        raise ReleaseError(f"existing {tag} release is not stable and published")
    return release


def _verify_release_tag(github, tag, expected_sha=None):
    ref = github.optional(_tag_path(tag))
    if ref is None:
        raise ReleaseError(f"release {tag} exists but its Git tag is missing")
    commit = tag_commit_sha(github, ref)
    if expected_sha is not None and commit != expected_sha:
        raise ReleaseError(
            f"tag {tag} points to {commit}, not expected source {expected_sha}")
    return commit


def _verify_published_version(github, tag, version):
    """Verify a no-op release tag points to source declaring this version."""
    commit = _verify_release_tag(github, tag)
    query = urllib.parse.urlencode({"ref": commit})
    path = f"/contents/pyproject.toml?{query}"
    result = github.request("GET", path)
    if (not isinstance(result, dict)
            or result.get("type") != "file"
            or result.get("path") != "pyproject.toml"
            or result.get("encoding") != "base64"
            or not isinstance(result.get("content"), str)):
        raise ReleaseError(
            f"could not verify pyproject.toml at release tag {tag}")
    try:
        encoded = re.sub(r"\s+", "", result["content"])
        source = base64.b64decode(encoded, validate=True).decode("utf-8")
        project = tomllib.loads(source).get("project")
        project_version = (
            project.get("version") if isinstance(project, dict) else None)
    except (ValueError, UnicodeDecodeError, KeyError,
            tomllib.TOMLDecodeError) as exc:
        raise ReleaseError(
            f"could not verify pyproject.toml at release tag {tag}") from exc
    if not isinstance(project_version, str):
        raise ReleaseError(
            f"could not verify pyproject.toml at release tag {tag}")
    if project_version != version:
        raise ReleaseError(
            f"release tag {tag} declares version {project_version!r}, "
            f"not {version!r}")


def wait_for_public_ci(github, sha, timeout=CI_WAIT_SECONDS,
                       interval=CI_POLL_SECONDS, clock=time.monotonic,
                       sleep=time.sleep):
    """Wait for the newest exact-SHA push run of the public main CI workflow."""
    query = urllib.parse.urlencode({
        "head_sha": sha,
        "event": "push",
        "branch": "main",
        "per_page": 100,
    })
    path = f"/actions/workflows/ci.yml/runs?{query}"
    started = clock()
    while True:
        result = github.request("GET", path)
        runs = result.get("workflow_runs", [])
        matching = [
            run for run in runs
            if run.get("head_sha") == sha
            and run.get("event") == "push"
            and run.get("head_branch") == "main"
            and run.get("path") == CI_WORKFLOW
        ]
        if matching:
            latest = max(
                matching,
                key=lambda run: (run.get("run_number", 0),
                                 run.get("run_attempt", 0)),
            )
            status, conclusion = latest.get("status"), latest.get("conclusion")
            if status == "completed":
                if conclusion != "success":
                    raise ReleaseError(
                        f"public CI for {sha} concluded {conclusion!r}; "
                        "a successful exact-SHA main push run is required")
                return latest
            if status not in {"queued", "in_progress", "waiting", "requested",
                              "pending"}:
                raise ReleaseError(
                    f"public CI for {sha} has unexpected status {status!r}")
        elapsed = clock() - started
        if elapsed >= timeout:
            raise ReleaseError(
                f"timed out after {timeout}s waiting for successful public CI "
                f"on main at {sha}")
        sleep(min(interval, timeout - elapsed))


def _create_tag(github, tag, sha):
    try:
        github.request("POST", "/git/refs", {
            "ref": f"refs/tags/{tag}",
            "sha": sha,
        })
    except GitHubAPIError as exc:
        # A concurrent identical run may have created it. Never update it:
        # read back and validate the immutable ref instead.
        if exc.status != 422:
            raise
    ref = github.optional(_tag_path(tag))
    if ref is None:
        raise ReleaseError(f"GitHub did not create tag {tag}")
    _verify_release_tag(github, tag, sha)


def _create_release(github, tag, version, notes):
    try:
        return github.request("POST", "/releases", {
            "tag_name": tag,
            "name": f"Stats MCP {version}",
            "body": notes,
            "draft": False,
            "prerelease": False,
        })
    except GitHubAPIError as exc:
        # A racing run may have completed the same release. It is safe only
        # if the resulting release is stable and has the validated tag.
        if exc.status != 422:
            raise
        release = _stable_release(github, tag)
        if release is None:
            raise
        return release


def create_or_verify_release(github, version, notes, sha, publish_new):
    tag = f"v{version}"
    if not re.fullmatch(r"[0-9a-f]{40}", sha or ""):
        raise ReleaseError("GITHUB_SHA must be a full 40-character commit SHA")
    existing = _stable_release(github, tag)

    if not publish_new:
        if existing is None:
            raise ReleaseError(
                f"{version} is already on PyPI, but stable GitHub release "
                f"{tag} is missing; refusing to tag a later source")
        _verify_published_version(github, tag, version)
        return "verified-existing"

    if existing is not None:
        _verify_release_tag(github, tag, sha)
        wait_for_public_ci(github, sha)
        return "already-released"

    # A tag without a release can be a previous partial attempt, but only
    # the identical source is safe to resume from.
    ref = github.optional(_tag_path(tag))
    if ref is not None and tag_commit_sha(github, ref) != sha:
        raise ReleaseError(f"existing tag {tag} points to a different source")

    wait_for_public_ci(github, sha)
    if ref is None:
        _create_tag(github, tag, sha)
    release = _create_release(github, tag, version, notes)
    if release.get("tag_name") != tag:
        raise ReleaseError("created GitHub release returned a conflicting tag")
    if release.get("draft") is not False or release.get("prerelease") is not False:
        raise ReleaseError("created GitHub release is not stable and published")
    _verify_release_tag(github, tag, sha)
    return "created"


def main():
    event = os.environ.get("GITHUB_EVENT_NAME")
    ref = os.environ.get("GITHUB_REF")
    if (event not in {"push", "workflow_dispatch"}
            or ref != "refs/heads/main"):
        raise ReleaseError(
            "release creation is allowed only for push or manual runs on main")
    publish_value = os.environ.get("PUBLISH_NEW_VERSION")
    if publish_value not in {"true", "false"}:
        raise ReleaseError("PUBLISH_NEW_VERSION must be true or false")
    version, notes = release_metadata()
    github = GitHub(
        os.environ.get("GITHUB_TOKEN"),
        os.environ.get("GITHUB_REPOSITORY"),
    )
    outcome = create_or_verify_release(
        github,
        version,
        notes,
        os.environ.get("GITHUB_SHA"),
        publish_value == "true",
    )
    print(f"GitHub release {version}: {outcome}")


if __name__ == "__main__":
    try:
        main()
    except (ReleaseError, OSError, KeyError, ValueError) as exc:
        print(f"github_release: {exc}", file=sys.stderr)
        raise SystemExit(1)
