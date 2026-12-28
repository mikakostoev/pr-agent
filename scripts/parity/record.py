#!/usr/bin/env python3
"""Record parity fixtures from the Python implementation.

The Rust port is compared against the Python code, not against a reading of it. This script
runs the real Python functions on fixed inputs and writes the results as deterministic JSON
under ``rust/fixtures/``. A Rust test (or ``cargo xtask parity``) then asserts equality.

Rules that keep the fixtures useful:

* inputs live in this file, so a case can be read without opening a second file;
* output is sorted and timestamp-free, so re-recording an unchanged implementation produces a
  byte-identical file and a real behaviour change shows up as a diff;
* nothing here needs a network call, a credential or a git remote.

Usage::

    PYTHONPATH=. .venv/bin/python scripts/parity/record.py            # every topic
    PYTHONPATH=. .venv/bin/python scripts/parity/record.py --topic yaml_repair
    PYTHONPATH=. .venv/bin/python scripts/parity/record.py --list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "rust" / "fixtures"


def _jsonable(value: Any) -> Any:
    """Convert a Python result into deterministic JSON.

    Sets become sorted lists, exceptions become a tagged object, and anything else falls back
    to ``repr`` so an unexpected shape is visible in the diff instead of silently dropped.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_jsonable(item) for item in sorted(value, key=repr)]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return {"__repr__": repr(value)}


def _result(fn: Callable[[], Any]) -> dict[str, Any]:
    """Run ``fn`` and capture either its value or its exception type and message."""
    try:
        return {"ok": True, "value": _jsonable(fn())}
    except Exception as exc:  # noqa: BLE001 - the fixture records the failure on purpose
        return {"ok": False, "error": type(exc).__name__, "message": str(exc)}


# --------------------------------------------------------------------------------------
# Topic: model-output YAML repair
# --------------------------------------------------------------------------------------

YAML_CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("plain_fenced", "```yaml\nkey: value\nlist:\n  - one\n  - two\n```", {}),
    ("bare_yaml_label", "yaml\nkey: value\n", {}),
    (
        "unquoted_relevant_line",
        "review:\n  key_issue: |\n    relevant line: print('hi')\n    suggestion content: use logging\n",
        {},
    ),
    (
        "trailing_sign_off",
        "```yaml\na: 1\n```\n\nHope this helps! Let me know if you need anything else.",
        {},
    ),
    ("control_chars", "key: value\x00\x01\nother: 2\n", {}),
    ("empty", "   \n\n  ", {}),
    ("not_yaml", "this is not: [valid", {}),
    ("preserve_null", "key:\n", {"preserve_null": True}),
    ("top_level_list", "```yaml\n- one\n- two\n```", {}),
    (
        "broken_then_repairable",
        "```yaml\nreview:\n  estimated_effort_to_review_[1-5]: 3\n  rating: |-\n    5\n```",
        {},
    ),
]


def record_yaml_repair() -> list[dict[str, Any]]:
    from pr_agent.algo.utils import load_yaml, try_fix_yaml

    cases = []
    for case_id, text, kwargs in YAML_CASES:
        cases.append(
            {
                "id": case_id,
                "input": {"text": text, "kwargs": kwargs},
                "load_yaml": _result(lambda text=text, kwargs=kwargs: load_yaml(text, **kwargs)),
                "try_fix_yaml": _result(lambda text=text, kwargs=kwargs: try_fix_yaml(text, **kwargs)),
            }
        )
    return cases


# --------------------------------------------------------------------------------------
# Topic: diff parsing and patch rewriting
# --------------------------------------------------------------------------------------

SAMPLE_PATCH = """@@ -1,4 +1,5 @@
 def first():
-    return 1
+    return 2
+
 
 def second():
     return 3
"""

SAMPLE_HEAD = """def first():
    return 2


def second():
    return 3
"""

DIFF_CASES: list[tuple[str, str]] = [
    ("two_files", """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-old
+new
diff --git a/b.py b/b.py
--- a/b.py
+++ b/b.py
@@ -2,0 +3 @@
+added
"""),
    ("single_hunk", """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-old
+new
"""),
    ("no_newline_marker", """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-old
+new
\\ No newline at end of file
"""),
]


def record_diff_patch() -> list[dict[str, Any]]:
    from pr_agent.algo.git_patch_processing import (
        count_patch_lines,
        decouple_and_convert_to_hunks_with_lines_numbers,
        handle_patch_deletions,
        split_diff_lines,
        to_hunk_only_patch,
    )
    from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo

    cases = []
    for case_id, diff in DIFF_CASES:
        cases.append(
            {
                "id": case_id,
                "input": {"diff": diff},
                "split_diff_lines": _result(lambda diff=diff: split_diff_lines(diff)),
                "hunk_fingerprint": _result(
                    lambda diff=diff: [
                        to_hunk_only_patch(chunk)
                        for chunk in _split_by_file(diff)
                    ]
                ),
            }
        )

    cases.append(
        {
            "id": "hunk_line_numbers",
            "input": {"patch": SAMPLE_PATCH, "head_file": SAMPLE_HEAD},
            "count_patch_lines": _result(lambda: count_patch_lines(SAMPLE_PATCH)),
            "numbered": _result(
                lambda: decouple_and_convert_to_hunks_with_lines_numbers(
                    SAMPLE_PATCH,
                    FilePatchInfo(
                        base_file=SAMPLE_HEAD,
                        head_file=SAMPLE_HEAD,
                        patch=SAMPLE_PATCH,
                        filename="a.py",
                        edit_type=EDIT_TYPE.MODIFIED,
                    ),
                )
            ),
        }
    )
    cases.append(
        {
            "id": "handle_deletions",
            "input": {"patch": SAMPLE_PATCH, "head_file": SAMPLE_HEAD},
            "handle_patch_deletions": _result(
                lambda: handle_patch_deletions(
                    SAMPLE_PATCH,
                    SAMPLE_HEAD,
                    SAMPLE_HEAD,
                    "a.py",
                    EDIT_TYPE.MODIFIED,
                )
            ),
        }
    )
    return cases


def _split_by_file(diff: str) -> list[str]:
    """Split a multi-file diff the way the providers hand it to the parser."""
    from pr_agent.algo.git_patch_processing import split_diff_lines

    chunks: list[list[str]] = []
    current: list[str] = []
    for line in split_diff_lines(diff):
        if line.startswith("diff --git ") and current:
            chunks.append(current)
            current = []
        current.append(line)
    if current:
        chunks.append(current)
    return ["\n".join(chunk) for chunk in chunks]


# --------------------------------------------------------------------------------------
# Topic: token counting
# --------------------------------------------------------------------------------------

TOKEN_CASES: list[tuple[str, str, str]] = [
    ("ascii_sentence", "The quick brown fox jumps over the lazy dog.", "gpt-4o-mini"),
    ("russian_sentence", "Быстрая коричневая лиса прыгает через ленивую собаку.", "gpt-4o-mini"),
    ("code_snippet", "def f(x):\n    return x + 1\n", "gpt-4o-mini"),
    ("emoji", "ship it 🚀🚀", "gpt-4o-mini"),
    ("empty", "", "gpt-4o-mini"),
    ("claude_model", "The quick brown fox", "claude-3-5-sonnet"),
]


def record_tokens() -> list[dict[str, Any]]:
    from pr_agent.algo.token_handler import TokenEncoder

    cases = []
    for case_id, text, model in TOKEN_CASES:
        def count(text: str = text, model: str = model) -> int:
            encoder = TokenEncoder.get_token_encoder(model)
            return len(encoder.encode(text))

        cases.append(
            {
                "id": case_id,
                "input": {"text": text, "model": model},
                "count": _result(count),
            }
        )
    return cases


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

TOPICS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "yaml_repair": record_yaml_repair,
    "diff_patch": record_diff_patch,
    "tokens": record_tokens,
}


def write_topic(topic: str, cases: list[dict[str, Any]]) -> Path:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "topic": topic,
        "generator": "scripts/parity/record.py",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "cases": cases,
    }
    path = FIXTURE_DIR / f"{topic}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", action="append", choices=sorted(TOPICS), help="record only this topic")
    parser.add_argument("--list", action="store_true", help="list topics and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name in sorted(TOPICS):
            print(name)
        return 0

    selected = args.topic or sorted(TOPICS)
    for topic in selected:
        cases = TOPICS[topic]()
        path = write_topic(topic, cases)
        failures = sum(1 for case in cases for key in ("count", "load_yaml", "try_fix_yaml") if isinstance(case.get(key), dict) and not case[key]["ok"])
        print(f"{topic}: {len(cases)} cases -> {path.relative_to(REPO_ROOT)} ({failures} recorded failures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
