#!/usr/bin/env python3
"""Check Markdown links: relative targets exist, external URLs answer.

Internal links are checked offline (file exists; #anchors are not
resolved). External links get a HEAD, falling back to GET, with a
short timeout; anything not 2xx/3xx is reported. Stdlib only.

Usage:
    python3 scripts/check_links.py [--internal-only] [file.md ...]

With no files, every *.md in the repo root and skill/ is checked.
Exit 1 if any link is broken. Run weekly by the maintenance
workflows (.gitea/workflows/maintenance.yml and the GitHub twin), so
a dead external link is a scheduled signal, not a PR blocker.
"""
import argparse
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SKIP_SCHEMES = ("mailto:", "tel:", "#")


def extract_links(text):
    return [m.group(1) for m in LINK.finditer(text)]


def internal_problems(root, md_path, links):
    problems = []
    base = os.path.dirname(os.path.join(root, md_path))
    for link in links:
        if link.startswith(SKIP_SCHEMES) or "://" in link:
            continue
        target = urllib.parse.unquote(link.split("#", 1)[0])
        if not target:
            continue
        if not os.path.exists(os.path.normpath(os.path.join(base, target))):
            problems.append(f"{md_path}: missing {link}")
    return problems


def external_problems(md_path, links, opener=None, timeout=10):
    problems = []
    opener = opener or urllib.request.urlopen
    for link in links:
        if not link.startswith(("http://", "https://")):
            continue
        request = urllib.request.Request(
            link, method="HEAD",
            headers={"User-Agent": "stats-mcp-link-check"})
        try:
            with opener(request, timeout=timeout) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 405, 501):
                # Some hosts refuse HEAD/bots; retry as GET before judging.
                try:
                    get = urllib.request.Request(
                        link, headers={"User-Agent": "stats-mcp-link-check"})
                    with opener(get, timeout=timeout) as response:
                        status = response.status
                except Exception as get_exc:  # noqa: BLE001 - report, not hide
                    problems.append(f"{md_path}: {link} -> {get_exc}")
                    continue
            else:
                problems.append(f"{md_path}: {link} -> HTTP {exc.code}")
                continue
        except Exception as exc:  # noqa: BLE001 - report, not hide
            problems.append(f"{md_path}: {link} -> {exc}")
            continue
        if status >= 400:
            problems.append(f"{md_path}: {link} -> HTTP {status}")
    return problems


def default_files(root):
    files = [name for name in sorted(os.listdir(root))
             if name.endswith(".md")]
    skill = os.path.join(root, "skill")
    if os.path.isdir(skill):
        files += [os.path.join("skill", name)
                  for name in sorted(os.listdir(skill))
                  if name.endswith(".md")]
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="Markdown files to check")
    parser.add_argument("--internal-only", action="store_true",
                        help="skip external URLs (offline, PR-safe)")
    parser.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    files = args.files or default_files(args.root)
    problems = []
    for md_path in files:
        with open(os.path.join(args.root, md_path), encoding="utf-8") as fh:
            links = extract_links(fh.read())
        problems += internal_problems(args.root, md_path, links)
        if not args.internal_only:
            problems += external_problems(md_path, links)
    for problem in problems:
        print(problem)
    print(f"check_links: {len(files)} files, {len(problems)} broken")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
