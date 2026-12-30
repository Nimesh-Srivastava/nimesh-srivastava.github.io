#!/usr/bin/env python3
"""Validate post structure, local links, code fences, and Python snippets.

Usage:
    python3 tools/check_content.py
    python3 tools/check_content.py --external
"""

import argparse
import ast
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS_DIR = ROOT / "_posts"
TABS_DIR = ROOT / "_tabs"
CODE_DIR = ROOT / "assets" / "code"

REQUIRED_FRONT_MATTER = ("title", "date", "categories", "tags", "description")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TAG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_ATTR_RE = re.compile(r"""(?:src|href)=["']([^"']+)["']""")


def post_slugs():
    slugs = set()
    for path in POSTS_DIR.rglob("*.md"):
        name = path.stem
        match = re.match(r"^\d{4}-\d{2}-\d{2}-(.+)$", name)
        if match:
            slugs.add(match.group(1))
    return slugs


def parse_front_matter(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return None
    return lines[1:end]


def check_front_matter(path, errors):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        errors.append(f"{path.relative_to(ROOT)}: missing front matter")
        return

    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        errors.append(f"{path.relative_to(ROOT)}: unterminated front matter")
        return

    block = lines[1:end]
    keys = {}
    for line in block:
        match = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if match:
            keys[match.group(1)] = match.group(2).strip()

    for key in REQUIRED_FRONT_MATTER:
        if not keys.get(key):
            errors.append(
                f"{path.relative_to(ROOT)}: missing or empty front matter field '{key}'"
            )

    date = keys.get("date", "").strip('"').strip("'")
    if date and not DATE_RE.match(date):
        errors.append(
            f"{path.relative_to(ROOT)}: date '{date}' is not YYYY-MM-DD"
        )

    filename_match = re.match(r"^(\d{4}-\d{2}-\d{2})-", path.stem)
    if filename_match and date and filename_match.group(1) != date:
        errors.append(
            f"{path.relative_to(ROOT)}: filename date does not match front matter date"
        )

    tags_value = keys.get("tags", "")
    tag_match = re.match(r"^\[(.*)\]$", tags_value)
    if tag_match:
        tags = [tag.strip() for tag in tag_match.group(1).split(",") if tag.strip()]
        for tag in tags:
            if not TAG_RE.match(tag):
                errors.append(
                    f"{path.relative_to(ROOT)}: tag '{tag}' should be lowercase kebab-case"
                )


def check_code_fences(path, errors):
    inside = False
    code_started = False
    fence_start = None

    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not inside:
            if stripped.startswith("```"):
                inside = True
                code_started = False
                fence_start = lineno
                language = stripped[3:].strip()
                if not language:
                    errors.append(
                        f"{path.relative_to(ROOT)}:{lineno}: code fence missing language tag"
                    )
        else:
            if stripped.startswith("```"):
                if stripped != "```":
                    errors.append(
                        f"{path.relative_to(ROOT)}:{lineno}: closing fence should be just ```"
                    )
                inside = False
                fence_start = None
            elif stripped and not code_started:
                code_started = True
                if line.startswith("    "):
                    errors.append(
                        f"{path.relative_to(ROOT)}:{lineno}: code block has extra leading indentation"
                    )

    if inside:
        errors.append(
            f"{path.relative_to(ROOT)}:{fence_start}: code fence was not closed"
        )


def check_links(path, slugs, errors):
    text = path.read_text(encoding="utf-8")
    targets = LINK_RE.findall(text) + HTML_ATTR_RE.findall(text)
    for target in targets:
        target = target.strip().strip("<>").split("#")[0].split("?")[0]
        if not target:
            continue
        if re.match(r"^(https?:|mailto:|//)", target):
            continue
        if target.startswith("/posts/"):
            slug = target[len("/posts/"):].strip("/")
            if slug and slug not in slugs:
                errors.append(
                    f"{path.relative_to(ROOT)}: internal post link '{target}' has no matching post"
                )
        elif target.startswith("/"):
            candidate = ROOT / target.lstrip("/")
            if not candidate.exists():
                errors.append(
                    f"{path.relative_to(ROOT)}: local link '{target}' does not exist"
                )
        else:
            candidate = (path.parent / target).resolve()
            if not candidate.exists() and not (ROOT / target).exists():
                errors.append(
                    f"{path.relative_to(ROOT)}: relative link '{target}' does not exist"
                )


def check_python_files(errors):
    for path in sorted(CODE_DIR.rglob("*.py")):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(ROOT)}: syntax error: {exc}")


def collect_external_links(paths):
    links = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for target in LINK_RE.findall(text) + HTML_ATTR_RE.findall(text):
            target = target.strip().strip("<>")
            if re.match(r"^https?://", target):
                links.add(target)
    return sorted(links)


def check_external_links(links, errors, warnings):
    for url in links:
        status = None
        try:
            for method in ("HEAD", "GET"):
                request = urllib.request.Request(
                    url,
                    method=method,
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; blog-link-checker/1.0)"
                    },
                )
                try:
                    with urllib.request.urlopen(request, timeout=15) as response:
                        status = response.status
                    break
                except urllib.error.HTTPError as exc:
                    status = exc.code
                    if method == "HEAD" and exc.code in (404, 405, 501):
                        continue
                    break

            if status is None or status >= 400:
                if status in (403, 429):
                    warnings.append(f"external link returned {status} (skipped): {url}")
                else:
                    errors.append(f"external link returned {status}: {url}")
        except Exception as exc:
            warnings.append(f"external link could not be checked ({exc}): {url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external",
        action="store_true",
        help="also check external http(s) links (can be slow or blocked)",
    )
    args = parser.parse_args()

    errors = []
    warnings = []

    posts = sorted(POSTS_DIR.rglob("*.md"))
    tabs = sorted(TABS_DIR.glob("*.md"))
    slugs = post_slugs()

    if not posts:
        errors.append("no posts found")

    for path in posts:
        check_front_matter(path, errors)

    for path in posts + tabs:
        check_code_fences(path, errors)
        check_links(path, slugs, errors)

    check_python_files(errors)

    if args.external:
        check_external_links(collect_external_links(posts + tabs), errors, warnings)

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        print(f"\nContent check failed with {len(errors)} error(s).")
        return 1

    print(
        f"Content check passed: {len(posts)} posts, "
        f"{len(tabs)} tabs, {len(slugs)} post links checked."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
