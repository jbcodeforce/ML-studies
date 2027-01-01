"""Unit tests for check_code_refs.py (stdlib only).

Run from the repo root:
    python -m unittest discover -s scripts -p 'test_*.py'
    python scripts/test_check_code_refs.py
"""

import importlib.util
import pathlib
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("check_code_refs.py")
spec = importlib.util.spec_from_file_location("check_code_refs", SCRIPT)
check_code_refs = importlib.util.module_from_spec(spec)
sys.modules["check_code_refs"] = check_code_refs
spec.loader.exec_module(check_code_refs)

REPO = "me/myrepo"


def build_tree(root: pathlib.Path) -> pathlib.Path:
    """Minimal repo: docs/ + code/ with a few known files."""
    (root / "code" / "LLM" / "langchain" / "openai").mkdir(parents=True)
    (root / "code" / "agents" / "langgraph").mkdir(parents=True)
    (root / "code" / "LLM" / "langchain" / "openai" / "agent.py").write_text(
        "line1\nline2\nline3\n")
    (root / "code" / "agents" / "langgraph" / "first_graph.py").write_text("x\n")
    (root / "docs" / "coding").mkdir(parents=True)
    return root


class ExtractGithubRefsTest(unittest.TestCase):
    def extract(self, line, **kw):
        return check_code_refs.extract_github_refs(line, REPO, kw.get("any_repo", False))

    def test_blob_main_ok(self):
        refs = self.extract("[a](https://github.com/me/myrepo/blob/main/code/LLM/langchain/openai/agent.py)")
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].target, "code/LLM/langchain/openai/agent.py")
        self.assertEqual(refs[0].ref, "main")
        self.assertEqual(refs[0].kind, "github-blob")

    def test_tree_with_fragment_and_title(self):
        refs = self.extract('[a](https://github.com/me/myrepo/tree/main/code/agents/langgraph#readme "t")')
        self.assertEqual(refs[0].kind, "github-tree")
        self.assertEqual(refs[0].target, "code/agents/langgraph")

    def test_pinned_sha_and_line_anchor(self):
        refs = self.extract("see https://github.com/me/myrepo/blob/7a9d7b86fac629e01ad65bc390b2c7e83d019da5/code/x.py#L17-L43")
        self.assertEqual(refs[0].fragment, "L17-L43")
        self.assertTrue(check_code_refs.PINNED_REF.match(refs[0].ref))

    def test_bad_scheme_flagged(self):
        refs = self.extract("[x](ttps://github.com/me/myrepo/tree/main/code/a.py)")
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].kind, "malformed")
        self.assertEqual(refs[0].reason, "bad-scheme")

    def test_missing_blob_tree_flagged(self):
        refs = self.extract("[x](https://github.com/me/myrepo/code/a.py)")
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].reason, "missing-blob-tree")

    def test_other_repo_and_other_dirs_ignored(self):
        self.assertEqual(self.extract("[x](https://github.com/other/repo/blob/main/code/a.py)"), [])
        self.assertEqual(self.extract("[x](https://github.com/me/myrepo/blob/main/e2e-demos/a.py)"), [])

    def test_raw_url(self):
        refs = self.extract("https://raw.githubusercontent.com/me/myrepo/main/code/a.py")
        self.assertEqual(refs[0].kind, "raw-github")


class RelativeAndBareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = build_tree(pathlib.Path(self.tmp.name))
        self.docs = self.root / "docs"
        self.code = self.root / "code"

    def tearDown(self):
        self.tmp.cleanup()

    def test_relative_link_into_code(self):
        ref = check_code_refs.resolve_relative(
            pathlib.Path("docs/coding/index.md"), "../../code/LLM/langchain/openai/agent.py",
            self.root, self.code)
        self.assertIsNotNone(ref)
        self.assertEqual(ref.target, "code/LLM/langchain/openai/agent.py")

    def test_relative_link_outside_code_ignored(self):
        self.assertIsNone(check_code_refs.resolve_relative(
            pathlib.Path("docs/coding/index.md"), "../ml/nlp.md", self.root, self.code))

    def test_bare_mention_not_from_url(self):
        # `pair-code/llm-comparator` and `github.com/.../code/` must not match.
        # pair-code/... must not match, but the prose mention must.
        self.assertEqual(check_code_refs.extract_bare_refs(
            "see [x](https://github.com/pair-code/llm-comparator) and code/LLM/langchain/bedrock folder"),
            ["code/LLM/langchain/bedrock"])
        self.assertEqual(check_code_refs.extract_bare_refs(
            "see `code/agents/langgraph/first_graph.py` here"),
            ["code/agents/langgraph/first_graph.py"])
        self.assertEqual(check_code_refs.extract_bare_refs("pattern code/<subject>/"), [])
        self.assertEqual(check_code_refs.extract_bare_refs("env at code/.venv"), [])


class CheckRefTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = build_tree(pathlib.Path(self.tmp.name))
        self.index = check_code_refs.CodeIndex(self.root / "code")
        self.cache: dict = {}
        self.source = pathlib.Path("docs/coding/index.md")

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, target, kind="github-blob", ref="main", fragment=""):
        return check_code_refs.check_ref(
            check_code_refs.Ref(self.source, 1, kind, target, target, ref=ref, fragment=fragment),
            self.source, self.index, self.cache)

    def test_ok(self):
        self.assertIsNone(self.check("code/LLM/langchain/openai/agent.py"))

    def test_missing_suggests_renamed_file(self):
        issue = self.check("code/agents/langgraph/FirstGraph.py")
        self.assertEqual(issue.severity, "ERROR")
        self.assertEqual(issue.suggestion, "code/agents/langgraph/first_graph.py")

    def test_case_mismatch_is_error_with_correction(self):
        issue = self.check("code/LLM/langchain/OpenAI/agent.py")
        self.assertEqual(issue.reason, "case mismatch (GitHub is case-sensitive)")
        self.assertEqual(issue.suggestion, "code/LLM/langchain/openai/agent.py")

    def test_pinned_missing_is_warning(self):
        issue = self.check("code/gone.py", ref="7a9d7b86fac629e01ad65bc390b2c7e83d019da5")
        self.assertEqual(issue.severity, "WARN")

    def test_line_anchor_beyond_eof(self):
        issue = self.check("code/LLM/langchain/openai/agent.py", fragment="L99")
        self.assertIsNotNone(issue)
        self.assertIn("beyond end of file", issue.reason)
        self.assertIsNone(self.check("code/LLM/langchain/openai/agent.py", fragment="L2-L3"))


class EndToEndTest(unittest.TestCase):
    def test_main_flags_bad_refs_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_tree(pathlib.Path(tmp))
            (root / "docs" / "coding" / "index.md").write_text(
                "# T\n"
                "[ok](https://github.com/me/myrepo/blob/main/code/LLM/langchain/openai/agent.py)\n"
                "[gone](https://github.com/me/myrepo/blob/main/code/LLM/langchain/openai/missing.py)\n"
                "[rel](../../code/agents/langgraph/first_graph.py)\n")
            code = check_code_refs.main(["--root", str(root), "--repo", REPO])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
