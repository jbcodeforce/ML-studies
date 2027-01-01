#!/usr/bin/env python3
"""
check_links.py - Scan documentation files for HTTP/HTTPS links and verify their reachability.

Usage:
    python3 scripts/check_links.py
    python3 scripts/check_links.py --path docs/
    python3 scripts/check_links.py --path docs/coding/git.md --verbose
    python3 scripts/check_links.py --workers 20 --timeout 10
"""

import argparse
import concurrent.futures
import json
import os
import re
import ssl
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, HTTPSHandler

# Default User-Agent to avoid being blocked by anti-bot protections
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# Common domains/placeholders to ignore by default
DEFAULT_IGNORED_DOMAINS = {
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "example.com",
    "example.org",
    "example.net",
    "my-domain.com",
    "your-domain.com",
    "yourdomain.com",
}

# Regex to identify URLs in text
# Matches markdown [text](http...), reference links [id]: http..., html href/src="http...", angle brackets <http...>, or plain http...
URL_REGEX = re.compile(
    r'(?:'
    r'\[(?:[^\]]*)\]\((https?://[^\s\)\"\'\>]+)\)|'             # Markdown [text](url)
    r'^\s*\[[^\]]+\]:\s*(https?://\S+)|'                        # Markdown [ref]: url
    r'(?:href|src|url)=[\"\'](https?://[^\"\'\s\>]+)[\"\']|'     # HTML href="..." / src="..."
    r'<((?:https?://)[^\s\>]+)>|'                               # Angle brackets <url>
    r'(?<![\(\"\'\=\<\!])(https?://[a-zA-Z0-9\-._~:/?#\[\]@!$&\'()*+,;%=]+)' # Bare URL
    r')',
    re.MULTILINE | re.IGNORECASE,
)

# Punctuation to trim from the end of bare URLs
TRAILING_PUNCTUATION = ".,;:!?)'\"}>]"


class LinkOccurrence:
    def __init__(self, file_path: str, line_number: int, context: str = ""):
        self.file_path = file_path
        self.line_number = line_number
        self.context = context

    def __repr__(self) -> str:
        return f"{self.file_path}:{self.line_number}"


class CheckResult:
    def __init__(
        self,
        url: str,
        reachable: bool,
        status_code: Optional[int] = None,
        reason: str = "",
        duration: float = 0.0,
        redirected_to: Optional[str] = None,
    ):
        self.url = url
        self.reachable = reachable
        self.status_code = status_code
        self.reason = reason
        self.duration = duration
        self.redirected_to = redirected_to


def clean_url(raw_url: str) -> str:
    """Clean trailing punctuation, anchor tags, and whitespace from a URL."""
    url = raw_url.strip()
    # Strip wrapping quotes or brackets if present
    while url and url[-1] in TRAILING_PUNCTUATION:
        # Check if the character is balanced (e.g. closing parenthesis in Wikipedia URLs)
        if url[-1] == ')' and url.count('(') >= url.count(')'):
            break
        url = url[:-1]
    return url


def is_ignored_url(url: str, ignored_domains: Set[str], ignore_patterns: List[re.Pattern]) -> bool:
    """Check if URL should be ignored based on domain or pattern."""
    try:
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            return True
        for domain in ignored_domains:
            if hostname == domain or hostname.endswith("." + domain):
                return True
        for pattern in ignore_patterns:
            if pattern.search(url):
                return True
    except Exception:
        return True
    return False


def extract_links_from_file(file_path: Path) -> List[Tuple[str, int, str]]:
    """
    Extract all HTTP/HTTPS links from a file.
    Returns list of (cleaned_url, line_number, line_content).
    """
    links: List[Tuple[str, int, str]] = []
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                # Skip comments or code blocks if necessary, but checking all lines is safer
                matches = URL_REGEX.findall(line)
                for match_tuple in matches:
                    # findall returns tuple of capture groups; pick the non-empty one
                    raw_url = next((m for m in match_tuple if m), "")
                    if raw_url:
                        url = clean_url(raw_url)
                        if url.startswith("http://") or url.startswith("https://"):
                            links.append((url, line_no, line.strip()))
    except Exception as e:
        print(f"Error reading {file_path}: {e}", file=sys.stderr)
    return links


def check_url(
    url: str,
    timeout: float = 10.0,
    allow_status: Optional[Set[int]] = None,
    verify_ssl: bool = True,
    user_agent: str = DEFAULT_USER_AGENT,
) -> CheckResult:
    """
    Assess if a URL is reachable.
    Tries HEAD request first, falls back to GET if HEAD is rejected (403, 404, 405, etc.).
    """
    if allow_status is None:
        allow_status = set()

    start_time = time.time()
    
    # Configure SSL context
    ctx = ssl.create_default_context()
    if not verify_ssl:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    opener = build_opener(HTTPSHandler(context=ctx))

    headers = {
        "User-Agent": user_agent,
        "Accept": "*/*",
    }

    # 1. Try HEAD request first
    head_req = Request(url, headers=headers, method="HEAD")
    try:
        with opener.open(head_req, timeout=timeout) as response:
            status = response.status
            duration = time.time() - start_time
            redirected = response.geturl() if response.geturl() != url else None
            # Any 2xx or 3xx is reachable
            if 200 <= status < 400 or status in allow_status:
                return CheckResult(url, reachable=True, status_code=status, reason="OK", duration=duration, redirected_to=redirected)
    except HTTPError as e:
        # Many servers (GitHub, Cloudflare, AWS, etc.) block HEAD requests with 403, 404, or 405 Method Not Allowed.
        # Fallback to GET for these cases before declaring unreachable.
        if e.code in (400, 401, 403, 404, 405, 429, 501, 503):
            pass  # Fall through to GET attempt below
        elif e.code in allow_status:
            return CheckResult(url, reachable=True, status_code=e.code, reason=f"Allowed status {e.code}", duration=time.time() - start_time)
        else:
            return CheckResult(url, reachable=False, status_code=e.code, reason=f"HTTP {e.code}: {e.reason}", duration=time.time() - start_time)
    except (URLError, TimeoutError, OSError) as e:
        reason_str = str(e.reason) if hasattr(e, "reason") else str(e)
        # Some servers reject HEAD outright by closing connection; try GET once
        if "timed out" in reason_str.lower() or "timeout" in reason_str.lower():
            # If timed out on HEAD, retry GET or fail
            pass
        else:
            pass

    # 2. Try GET request (read small chunk only)
    get_req = Request(url, headers={**headers, "Range": "bytes=0-1024"}, method="GET")
    try:
        with opener.open(get_req, timeout=timeout) as response:
            status = response.status
            duration = time.time() - start_time
            redirected = response.geturl() if response.geturl() != url else None
            if 200 <= status < 400 or status in allow_status:
                return CheckResult(url, reachable=True, status_code=status, reason="OK", duration=duration, redirected_to=redirected)
            return CheckResult(url, reachable=False, status_code=status, reason=f"HTTP {status}", duration=duration)
    except HTTPError as e:
        if 200 <= e.code < 400 or e.code in allow_status:
            return CheckResult(url, reachable=True, status_code=e.code, reason=f"HTTP {e.code}", duration=time.time() - start_time)
        # Cloudflare / anti-bot 403/429
        return CheckResult(url, reachable=False, status_code=e.code, reason=f"HTTP {e.code}: {e.reason}", duration=time.time() - start_time)
    except URLError as e:
        reason_str = str(e.reason) if hasattr(e, "reason") else str(e)
        return CheckResult(url, reachable=False, status_code=None, reason=reason_str, duration=time.time() - start_time)
    except Exception as e:
        return CheckResult(url, reachable=False, status_code=None, reason=str(e), duration=time.time() - start_time)


def scan_paths(
    target_path: Path,
    extensions: Set[str],
) -> Dict[str, List[LinkOccurrence]]:
    """
    Recursively find files matching extensions and extract all URLs.
    Returns mapping: {url: [LinkOccurrence, ...]}
    """
    url_occurrences: Dict[str, List[LinkOccurrence]] = defaultdict(list)

    if target_path.is_file():
        file_list = [target_path]
    elif target_path.is_dir():
        file_list = [
            p for p in target_path.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        ]
    else:
        print(f"Path does not exist: {target_path}", file=sys.stderr)
        return url_occurrences

    for file_path in sorted(file_list):
        rel_path = str(file_path)
        extracted = extract_links_from_file(file_path)
        for url, line_no, context in extracted:
            url_occurrences[url].append(LinkOccurrence(rel_path, line_no, context))

    return url_occurrences


def main():
    parser = argparse.ArgumentParser(
        description="Scan documentation files for HTTP/HTTPS links and verify their reachability.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--path", "-p",
        default="docs",
        help="Path to directory or file to scan (default: docs)",
    )
    parser.add_argument(
        "--ext",
        default=".md,.markdown,.html",
        help="Comma-separated file extensions to scan (default: .md,.markdown,.html)",
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=20,
        help="Number of concurrent worker threads (default: 20)",
    )
    parser.add_argument(
        "--timeout", "-t",
        type=float,
        default=10.0,
        help="HTTP request timeout in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--allow-status",
        default="403,429",
        help="Comma-separated HTTP status codes to treat as reachable (e.g. 403,429 for bot-protected URLs, default: 403,429)",
    )
    parser.add_argument(
        "--ignore-domain",
        action="append",
        default=[],
        help="Domain name to ignore (can be specified multiple times)",
    )
    parser.add_argument(
        "--ignore-pattern",
        action="append",
        default=[],
        help="Regex pattern for URLs to ignore (can be specified multiple times)",
    )
    parser.add_argument(
        "--insecure", "-k",
        action="store_true",
        help="Disable SSL certificate verification",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed progress and reachable URLs",
    )
    parser.add_argument(
        "--output", "-o",
        help="Save report to file (supports .json, .md, or .txt based on extension)",
    )

    args = parser.parse_args()

    extensions = {f".{ext.lstrip('.')}".lower() for ext in args.ext.split(",")}
    target_path = Path(args.path)

    # Parse allowed status codes
    allowed_status_codes: Set[int] = set()
    if args.allow_status:
        for code in args.allow_status.split(","):
            code = code.strip()
            if code.isdigit():
                allowed_status_codes.add(int(code))

    # Ignored domains & patterns
    ignored_domains = set(DEFAULT_IGNORED_DOMAINS)
    for d in args.ignore_domain:
        ignored_domains.add(d.strip().lower())

    ignore_patterns = [re.compile(p) for p in args.ignore_pattern if p.strip()]

    print(f"🔍 Scanning for links in: {target_path} (extensions: {', '.join(sorted(extensions))})")
    url_occurrences = scan_paths(target_path, extensions)

    total_links_found = sum(len(locs) for locs in url_occurrences.values())
    unique_urls = list(url_occurrences.keys())
    print(f"📊 Found {total_links_found} total link references ({len(unique_urls)} unique URLs).")

    # Filter out ignored URLs
    urls_to_check = []
    ignored_count = 0
    for u in unique_urls:
        if is_ignored_url(u, ignored_domains, ignore_patterns):
            ignored_count += 1
            if args.verbose:
                print(f"  ⏭️  Ignored: {u}")
        else:
            urls_to_check.append(u)

    if ignored_count:
        print(f"⏭️  Ignored {ignored_count} placeholder / local URLs.")

    print(f"🚀 Checking {len(urls_to_check)} unique URLs with {args.workers} worker threads (timeout: {args.timeout}s)...\n")

    results: Dict[str, CheckResult] = {}
    completed = 0
    total = len(urls_to_check)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_url = {
            executor.submit(
                check_url,
                url,
                timeout=args.timeout,
                allow_status=allowed_status_codes,
                verify_ssl=not args.insecure,
            ): url
            for url in urls_to_check
        }

        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            try:
                res = future.result()
            except Exception as e:
                res = CheckResult(url, reachable=False, reason=f"Unexpected error: {e}")
            results[url] = res
            completed += 1

            if args.verbose:
                if res.reachable:
                    status_desc = f"HTTP {res.status_code}" if res.status_code else "OK"
                    print(f"  [{completed}/{total}] ✅ {url} ({status_desc}, {res.duration:.2f}s)")
                else:
                    print(f"  [{completed}/{total}] ❌ {url} ({res.reason})")
            else:
                # Progress indicator
                if completed % 25 == 0 or completed == total:
                    print(f"  Checked {completed}/{total} URLs...", end="\r", flush=True)

    if not args.verbose:
        print(" " * 50, end="\r")  # Clear progress line

    # Separate reachable and unreachable
    reachable_results = [r for r in results.values() if r.reachable]
    unreachable_results = [r for r in results.values() if not r.reachable]

    print("\n" + "=" * 80)
    print("📋 LINK CHECK RESULTS")
    print("=" * 80)
    print(f"Total Unique URLs Checked : {len(urls_to_check)}")
    print(f"Reachable URLs            : {len(reachable_results)} ✅")
    print(f"Unreachable URLs          : {len(unreachable_results)} ❌")
    print("=" * 80 + "\n")

    if unreachable_results:
        print("❌ UNREACHABLE LINKS LIST:")
        print("-" * 80)
        # Sort by URL
        unreachable_results.sort(key=lambda r: r.url)
        for idx, res in enumerate(unreachable_results, start=1):
            occurrences = url_occurrences.get(res.url, [])
            reason_display = res.reason
            if res.status_code and not res.reason.startswith(f"HTTP {res.status_code}"):
                reason_display = f"HTTP {res.status_code}: {res.reason}"
            print(f"\n{idx}. URL: {res.url}")
            print(f"   Reason: {reason_display}")
            print(f"   Occurrences ({len(occurrences)}):")
            for occ in occurrences:
                print(f"     • {occ.file_path}:{occ.line_number}")
        print("\n" + "-" * 80)
    else:
        print("🎉 Great news! All checked URLs are reachable.")

    # Export report if requested
    if args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() == ".json":
            export_data = {
                "summary": {
                    "total_checked": len(urls_to_check),
                    "reachable": len(reachable_results),
                    "unreachable": len(unreachable_results),
                },
                "unreachable_links": [
                    {
                        "url": r.url,
                        "status_code": r.status_code,
                        "reason": r.reason,
                        "occurrences": [
                            {"file": occ.file_path, "line": occ.line_number}
                            for occ in url_occurrences.get(r.url, [])
                        ],
                    }
                    for r in unreachable_results
                ],
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2)
            print(f"\n📁 Report saved to {out_path} (JSON format).")
        elif out_path.suffix.lower() == ".md":
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("# Link Reachability Report\n\n")
                f.write(f"- **Total Checked**: {len(urls_to_check)}\n")
                f.write(f"- **Reachable**: {len(reachable_results)}\n")
                f.write(f"- **Unreachable**: {len(unreachable_results)}\n\n")
                f.write("## Unreachable Links\n\n")
                if unreachable_results:
                    for r in unreachable_results:
                        f.write(f"### `{r.url}`\n\n")
                        f.write(f"- **Reason**: {r.reason}\n")
                        f.write(f"- **Occurrences**:\n")
                        for occ in url_occurrences.get(r.url, []):
                            f.write(f"  - [`{occ.file_path}:{occ.line_number}`]({occ.file_path})\n")
                        f.write("\n")
                else:
                    f.write("All links are reachable!\n")
            print(f"\n📁 Report saved to {out_path} (Markdown format).")
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"Link Reachability Report\n")
                f.write(f"Total: {len(urls_to_check)}, Reachable: {len(reachable_results)}, Unreachable: {len(unreachable_results)}\n\n")
                for r in unreachable_results:
                    f.write(f"URL: {r.url}\nReason: {r.reason}\nOccurrences:\n")
                    for occ in url_occurrences.get(r.url, []):
                        f.write(f"  {occ.file_path}:{occ.line_number}\n")
                    f.write("\n")
            print(f"\n📁 Report saved to {out_path}.")

    # Exit with code 1 if unreachable links were found, else 0
    sys.exit(1 if unreachable_results else 0)


if __name__ == "__main__":
    main()
