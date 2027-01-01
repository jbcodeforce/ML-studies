#!/usr/bin/env python3
"""Check that references from docs Markdown files to files under ``code/`` still resolve.

Unlike ``check_links.py`` (which verifies HTTP reachability), this tool works
offline: it validates, against the local checkout, every reference in
``docs/**/*.md`` that points into ``code/``:

* GitHub ``blob``/``tree`` URLs and ``raw.githubusercontent.com`` URLs for this
  repository (e.g. ``.../blob/main/code/LLM/...``), including ``#L<n>`` line
  anchors;
* relative Markdown links (inline, image, reference-definition, HTML
  ``href``/``src``) that resolve under ``code/``;
* bare ``code/...`` mentions in prose or inline code (outside fenced blocks).

It reports missing paths, case-only mismatches (checked component by
component, since macOS filesystems are case-insensitive but GitHub is not),
bad schemes (``ttps://``), malformed GitHub URLs, and line anchors beyond
end-of-file.  For missing paths it suggests the closest existing path
(exact-case fix, unique basename match, or nearest edit distance).

References to other repositories or other top-level directories
(``e2e-demos/``, ``jupyter/``, ...) are out of scope.  Pinned-commit URLs
(40-hex ref) are reported as warnings when missing, since the file may have
existed at that commit; branch refs (``main``, ...) are errors.

Usage:
    uv run python scripts/check_code_refs.py
    uv run python scripts/check_code_refs.py --format json --strict
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_REPO = "jbcodeforce/ML-studies"
# 40-hex commit SHAs are pinned refs; everything else is treated as a branch.
PINNED_REF = re.compile(r"^[0-9a-fA-F]{40}$")

# Any github.com / raw.githubusercontent.com URL token (scheme may be broken).
URL_RE = re.compile(r"(?:https?|ttps)://(?:github\.com|raw\.githubusercontent\.com)/[^\s\)\]'\"]+")
# Markdown inline link / image: [text](dest) or ![alt](dest), optional title,
# destination optionally wrapped in <>.
MD_LINK_RE = re.compile(
    r"!?\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s\)]+))(?:\s+[\"'][^\"']*[\"'])?\s*\)"
)
# Reference definition: [id]: dest
REF_DEF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))")
HTML_ATTR_RE = re.compile(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
# Bare `code/...` mention: preceded by start-of-line, whitespace, quote,
# backtick or bracket (so `github.com/.../code/` and `pair-code/...` do not match).
BARE_RE = re.compile(r"(?:^|[\s`'\"(\[])(code/[^\s`'\"\)\]<]+)")

# Components never worth suggesting / scanning for bare mentions.
SKIP_COMPONENTS = {".venv", "__pycache__"}


@dataclass
class Ref:
    """A single reference to a path under ``code/`` found in a Markdown file."""

    source: Path  # Markdown file, relative to repo root
    line: int
    kind: str  # github-blob | github-tree | raw-github | relative-link | bare-mention | malformed
    target: str  # path relative to repo root, e.g. code/LLM/...py (fragment stripped)
    display: str  # as written in the Markdown (URL or link destination)
    ref: str = ""  # git ref for GitHub URLs (branch name or SHA), else ""
    fragment: str = ""  # e.g. "L24" or "L24-L30"
    reason: str = ""  # precomputed reason for malformed refs (bad-scheme, ...)


@dataclass
class Issue:
    source: Path
    line: int
    severity: str  # ERROR | WARN
    kind: str
    target: str
    reason: str
    suggestion: str = ""


class CodeIndex:
    """Case-sensitive view of ``code/`` plus a lookup index for suggestions."""

    def __init__(self, code_dir: Path):
        self.code_dir = code_dir
        self._dir_names: dict[Path, set[str]] = {}
        self.paths: set[str] = set()  # every file/dir under code/, repo-relative POSIX
        self._build()

    def _build(self) -> None:
        for dirpath, dirnames, filenames in os.walk(self.code_dir):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in SKIP_COMPONENTS
            )
            base = Path(dirpath)
            for name in sorted(dirnames) + sorted(filenames):
                rel = (base / name).relative_to(self.code_dir.parent).as_posix()
                self.paths.add(rel)

    def dir_names(self, directory: Path) -> set[str]:
        if directory not in self._dir_names:
            try:
                self._dir_names[directory] = {entry.name for entry in directory.iterdir()}
            except OSError:
                self._dir_names[directory] = set()
        return self._dir_names[directory]

    def exists_exact(self, rel_posix: str) -> tuple[bool, str | None]:
        """Case-sensitive existence check.

        Returns ``(True, None)`` if the path exists with exact casing, else
        ``(False, actual)`` where ``actual`` is the case-corrected path when
        every component matches only case-insensitively, else ``None``.
        """
        rel_posix = rel_posix.rstrip("/")
        cur = self.code_dir.parent
        corrected: list[str] = []
        for part in rel_posix.split("/"):
            if not part:
                continue
            names = self.dir_names(cur)
            if part in names:
                corrected.append(part)
                cur = cur / part
                continue
            ci = [n for n in names if n.lower() == part.lower()]
            if len(ci) == 1:
                corrected.append(ci[0])
                cur = cur / ci[0]
                continue
            return False, None
        # Reached the end but with a differently-cased component: not an
        # exact match (GitHub URLs are case-sensitive), report the fix.
        if "/".join(corrected) != rel_posix:
            return False, "/".join(corrected)
        return True, None

    def suggest(self, rel_posix: str) -> str:
        """Best existing replacement for a missing path, or ``""``."""
        # 1. Only the casing is wrong.
        _, corrected = self.exists_exact(rel_posix)
        if corrected:
            return corrected
        # 2. Unique file with the same basename anywhere under code/.
        basename = rel_posix.rsplit("/", 1)[-1].lower()
        same = [p for p in self.paths if p.rsplit("/", 1)[-1].lower() == basename]
        if len(same) == 1:
            return same[0]
        # 3. Nearest basename (full-path ratios are inflated by the shared
        #    `code/...` prefix, so compare basenames only).
        target_base = rel_posix.rsplit("/", 1)[-1]
        best, best_ratio = "", 0.0
        for candidate in sorted(self.paths):
            ratio = difflib.SequenceMatcher(
                None, target_base, candidate.rsplit("/", 1)[-1]).ratio()
            if ratio > best_ratio:
                best, best_ratio = candidate, ratio
        return best if best_ratio >= 0.65 else ""


def detect_repo(root: Path) -> str:
    """Owner/repo of the ``origin`` remote, falling back to ``DEFAULT_REPO``."""
    try:
        url = subprocess.run(
            ["git", "-C", str(root), "remote", "get-url", "origin"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return DEFAULT_REPO
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?$", url)
    return f"{m.group(1)}/{m.group(2)}" if m else DEFAULT_REPO


def _split_fragment(target: str) -> tuple[str, str]:
    path, _, frag = target.partition("#")
    return path, frag


def extract_github_refs(line: str, repo: str, any_repo: bool) -> list[Ref]:
    """GitHub/raw URLs in a line whose path is (or should be) under ``code/``."""
    refs: list[Ref] = []
    for match in URL_RE.finditer(line):
        display = match.group(0).rstrip(".,;")
        parsed = urllib.parse.urlparse(display)
        if parsed.scheme not in ("http", "https"):
            refs.append(Ref(Path(""), 0, "malformed", display, display,
                            reason="bad-scheme"))
            continue
        parts = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
        if not parts:
            continue
        if parsed.netloc == "raw.githubusercontent.com":
            # /<owner>/<repo>/<ref>/<path...>
            if len(parts) < 4:
                continue
            owner_repo, ref, rest = f"{parts[0]}/{parts[1]}", parts[2], "/".join(parts[3:])
        elif len(parts) >= 4 and parts[2] in ("blob", "tree"):
            # /<owner>/<repo>/<blob|tree>/<ref>/<path...>
            owner_repo, ref, rest = f"{parts[0]}/{parts[1]}", parts[3], "/".join(parts[4:])
        else:
            # No blob/tree segment: only interesting if a code/ segment shows
            # up after the repo name (a mangled blob/tree URL).
            if "code" in parts[2:] and (any_repo or f"{parts[0]}/{parts[1]}" == repo):
                refs.append(Ref(Path(""), 0, "malformed", display, display,
                                reason="missing-blob-tree"))
            continue
        if not any_repo and owner_repo != repo:
            continue
        if not rest.startswith("code/"):
            continue
        kind = "raw-github" if parsed.netloc == "raw.githubusercontent.com" else f"github-{parts[2]}"
        path_part, fragment = rest, parsed.fragment
        refs.append(Ref(Path(""), 0, kind, path_part, display, ref=ref, fragment=fragment))
    return refs


def extract_markdown_links(line: str) -> tuple[list[str], str]:
    """Link destinations in a line plus a copy of the line with links masked."""
    dests: list[str] = []
    masked = list(line)

    def blank(start: int, end: int) -> None:
        for i in range(start, end):
            masked[i] = " "

    for pattern in (MD_LINK_RE, REF_DEF_RE, HTML_ATTR_RE):
        for m in pattern.finditer(line):
            dest = m.group(1) or m.group(2)
            if dest:
                dests.append(dest)
            blank(*m.span())
    return dests, "".join(masked)


def resolve_relative(source: Path, dest: str, root: Path, code_dir: Path) -> Ref | None:
    """Resolve a relative link destination; return a Ref only if under code/."""
    if not dest or dest.startswith(("#", "mailto:", "data:", "//")):
        return None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", dest):  # any absolute URL/scheme
        return None
    path_part, fragment = _split_fragment(dest)
    path_part = urllib.parse.unquote(path_part).split("?")[0]
    if not path_part:
        return None
    if path_part.startswith("/"):
        return None
    if path_part.split("/")[0] == "code":
        candidate = Path(os.path.normpath(root / path_part))
    else:
        candidate = Path(os.path.normpath(root / source.parent / path_part))
    try:
        rel = candidate.relative_to(root / code_dir)
    except ValueError:
        return None
    if not str(rel):
        return None  # link to code/ itself is a directory root, not a file ref
    return Ref(source, 0, "relative-link", f"{code_dir.name}/{rel.as_posix()}",
               dest, fragment=fragment)


def extract_bare_refs(masked_line: str) -> list[str]:
    """Bare ``code/...`` mentions outside link syntax."""
    found = []
    for m in BARE_RE.finditer(masked_line):
        token = m.group(1).rstrip(".,;:!?")
        if any(c in token for c in "*{}<") or token.endswith("..."):
            continue  # glob / placeholder / truncated example, not a real path
        if any(part.startswith(".") for part in token.split("/")[1:]):
            continue  # .venv, .git, ...: local artefacts, not tracked files
        if len(token.split("/")) < 2:
            continue
        found.append(token)
    return found


def line_count(path: Path, cache: dict[Path, int]) -> int:
    if path not in cache:
        try:
            data = path.read_bytes()
        except OSError:
            return 0
        cache[path] = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    return cache[path]


def check_ref(ref: Ref, source: Path, index: CodeIndex, cache: dict[Path, int]) -> Issue | None:
    """Validate one reference; return an Issue or None if coherent."""
    severity = "WARN" if PINNED_REF.match(ref.ref) else "ERROR"
    if ref.kind == "malformed":
        return Issue(source, ref.line, "ERROR", "malformed", ref.target,
                     ref.reason, suggestion="")
    if ref.kind == "relative-link" or ref.kind == "bare-mention":
        severity = "ERROR"
    exists, corrected = index.exists_exact(ref.target)
    if not exists:
        if corrected:
            return Issue(source, ref.line, severity, ref.kind, ref.target,
                         "case mismatch (GitHub is case-sensitive)",
                         suggestion=corrected)
        return Issue(source, ref.line, severity, ref.kind, ref.target,
                     "path does not exist", suggestion=index.suggest(ref.target))
    # Line anchors: only meaningful for existing files.
    m = re.match(r"^L(\d+)(?:-L?(\d+))?$", ref.fragment)
    if m and ref.target.rsplit("/", 1)[-1] not in ("",):
        abs_path = index.code_dir.parent / ref.target
        if abs_path.is_file():
            end_line = int(m.group(2) or m.group(1))
            total = line_count(abs_path, cache)
            if end_line > total:
                return Issue(source, ref.line, severity, ref.kind, ref.target,
                             f"line anchor #{ref.fragment} beyond end of file ({total} lines)")
    return None


def scan_file(path: Path, root: Path, code_dir: Path, repo: str,
              any_repo: bool, index: CodeIndex, cache: dict[Path, int],
              issues: list[Issue], counter: dict[str, int]) -> None:
    source = path.relative_to(root)
    in_fence = False
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        refs: list[Ref] = []
        for r in extract_github_refs(line, repo, any_repo):
            r.source, r.line = source, lineno
            refs.append(r)
        if not in_fence:
            dests, masked = extract_markdown_links(line)
            for dest in dests:
                rel = resolve_relative(source, dest, root, code_dir)
                if rel:
                    rel.line = lineno
                    refs.append(rel)
            for token in extract_bare_refs(masked):
                refs.append(Ref(source, lineno, "bare-mention", token, token))
        for ref in refs:
            counter["checked"] += 1
            issue = check_ref(ref, source, index, cache)
            if issue:
                issues.append(issue)
                counter[issue.severity.lower()] += 1
            else:
                counter["ok"] += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."), help="repo root (default: .)")
    parser.add_argument("--docs", type=Path, default=Path("docs"), help="docs dir, relative to --root")
    parser.add_argument("--code-dir", type=Path, default=Path("code"), help="code dir, relative to --root")
    parser.add_argument("--repo", default=None, help="owner/repo for GitHub URLs (default: origin remote)")
    parser.add_argument("--any-repo", action="store_true", help="also check code/ paths in other GitHub repos")
    parser.add_argument("--strict", action="store_true", help="fail on warnings too")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    docs_dir = root / args.docs
    code_dir = root / args.code_dir
    if not docs_dir.is_dir():
        print(f"docs directory not found: {docs_dir}", file=sys.stderr)
        return 2
    if not code_dir.is_dir():
        print(f"code directory not found: {code_dir}", file=sys.stderr)
        return 2
    repo = args.repo or detect_repo(root)
    index = CodeIndex(code_dir)
    issues: list[Issue] = []
    counter = {"checked": 0, "ok": 0, "error": 0, "warn": 0}
    cache: dict[Path, int] = {}
    files = sorted(docs_dir.rglob("*.md"))
    for md_file in files:
        scan_file(md_file, root, code_dir, repo, args.any_repo, index, cache, issues, counter)

    if args.format == "json":
        print(json.dumps({
            "repo": repo, "docs": str(args.docs), "code_dir": str(args.code_dir),
            "files_scanned": len(files), **counter,
            "issues": [
                {"source": str(i.source), "line": i.line, "severity": i.severity,
                 "kind": i.kind, "target": i.target, "reason": i.reason,
                 "suggestion": i.suggestion}
                for i in issues
            ],
        }, indent=2))
    else:
        for issue in issues:
            hint = f"  -> suggestion: {issue.suggestion}" if issue.suggestion else ""
            print(f"{issue.source}:{issue.line}: {issue.severity} [{issue.kind}] "
                  f"{issue.target} — {issue.reason}{hint}")
        print(f"\nChecked {counter['checked']} references in {len(files)} files "
              f"({args.docs}/ -> {args.code_dir}/, repo {repo}): "
              f"{counter['ok']} ok, {counter['error']} errors, {counter['warn']} warnings")
    return 1 if counter["error"] or (args.strict and counter["warn"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
