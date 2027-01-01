# Set of tools and scripts to manage content in this repo

## Check links from docs to URLs or files

```sh
uv run python scripts/check_links.py --path docs/ --workers 20 --timeout 10
```

`check_links.py` verifies HTTP reachability of external URLs. The companion
`check_code_refs.py` works offline and checks that references from
`docs/**/*.md` to files under `code/` still resolve in the local checkout:
GitHub `blob`/`tree` and `raw.githubusercontent.com` URLs (including `#L<n>`
line anchors), relative Markdown links, and bare `code/...` mentions. It
flags missing paths, case-only mismatches, bad schemes (`ttps://`), malformed
GitHub URLs, and line anchors past end-of-file, with a suggested replacement
when one can be found. Missing pinned-commit (SHA) refs are warnings;
branch refs are errors. Exits 1 on any error (add `--strict` to fail on
warnings too).

```sh
uv run python scripts/check_code_refs.py               # text report
uv run python scripts/check_code_refs.py --format json
python -m unittest discover -s scripts -p 'test_*.py'  # unit tests
```