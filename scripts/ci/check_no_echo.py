#!/usr/bin/env python3
"""Fail when a PR adds a raise/log site whose message is not a plain string literal.

Only sites that include at least one line ADDED against the merge base are
checked; existing lines are untouched. A violating added site passes only if one
of its lines carries ``# no-echo-ok: <non-empty reason>``.

Output lists ``file:line: rule`` only, never the message text.

Exit codes: 0 clean, 1 violations, 2 base cannot be resolved.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize

LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
MARKER = re.compile(r"#\s*no-echo-ok:\s*\S")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
MATH_MODULES = {"math", "cmath", "numpy", "torch"}
PATHSPEC = ":(glob)traigent/**/*.py"


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=off", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def added_lines(base: str) -> dict[str, set[int]] | None:
    """Map file path -> added line numbers for ``base...HEAD``; None if unresolvable."""
    if _git("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}").returncode != 0:
        return None
    proc = _git(
        "diff",
        "--unified=0",
        "--no-color",
        "--no-renames",
        f"{base}...HEAD",
        "--",
        PATHSPEC,
    )
    if proc.returncode != 0:
        return None
    result: dict[str, set[int]] = {}
    current: str | None = None
    # State machine: the path comes only from "diff --git" headers and ranges only
    # from "@@" lines, so an added content line such as "+++ x" is never a header.
    for line in proc.stdout.splitlines():
        if line.startswith("diff --git "):
            current = line.rsplit(" b/", 1)[1] if " b/" in line else None
            if current is not None:
                result.setdefault(current, set())
            continue
        match = HUNK.match(line)
        if match and current is not None:
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            result[current].update(range(start, start + count))
    return {path: lines for path, lines in result.items() if lines}


def _is_str_literal(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def math_names(tree: ast.AST) -> set[str]:
    """Names bound in this module by an import of math/cmath/numpy/torch."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in MATH_MODULES:
                    names.add(alias.asname or top)
    return names


def site_violation(node: ast.AST, exempt: frozenset[str] = frozenset()) -> str | None:
    """Return the violated rule name for a raise/log site, or None."""
    if isinstance(node, ast.Raise):
        call = node.exc
        if not isinstance(call, ast.Call):
            return None
        if call.args and not _is_str_literal(call.args[0]):
            return "raise-message-not-literal"
        for keyword in call.keywords:
            if keyword.arg in ("message", "msg") and not _is_str_literal(keyword.value):
                return "raise-message-not-literal"
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    method = node.func.attr
    if method not in LOG_METHODS:
        return None
    index = 0
    if method == "log":
        # logger.log(level, msg, ...); only names imported from math-style modules are exempt.
        if isinstance(node.func.value, ast.Name) and node.func.value.id in exempt:
            return None
        index = 1
    if len(node.args) > index:
        if not _is_str_literal(node.args[index]):
            return "log-message-not-literal"
        if len(node.args) > index + 1:
            return "log-extra-positional-args"
    for keyword in node.keywords:
        if keyword.arg == "msg" and not _is_str_literal(keyword.value):
            return "log-message-not-literal"
    return None


def _marker_lines(source: str) -> set[int]:
    """Line numbers carrying a real COMMENT token with a non-empty marker reason."""
    lines: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and MARKER.match(tok.string):
                lines.add(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return lines


def scan_file(path: str, added: set[int]) -> list[tuple[int, str]]:
    shown = _git("show", f"HEAD:{path}")
    if shown.returncode != 0:
        return [(min(added), "unparsable-file")]
    source = shown.stdout
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError):
        return [(min(added), "unparsable-file")]
    marker_lines = _marker_lines(source)
    exempt = frozenset(math_names(tree))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        rule = site_violation(node, exempt)
        if rule is None:
            continue
        start = node.lineno
        end = getattr(node, "end_lineno", None) or start
        span = range(start, end + 1)
        if not added.intersection(span):
            continue
        if marker_lines.intersection(span):
            continue
        first_added = min(added.intersection(span))
        found.append((first_added, rule))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="merge-base commit to diff against"
    )
    args = parser.parse_args(argv)
    changed = added_lines(args.base)
    if changed is None:
        print("no-echo: cannot resolve --base or its diff against HEAD")
        return 2
    violations: list[tuple[str, int, str]] = []
    for path in sorted(changed):
        for line, rule in scan_file(path, changed[path]):
            violations.append((path, line, rule))
    for path, line, rule in sorted(violations):
        print(f"{path}:{line}: {rule}")
    if violations:
        print(
            f"no-echo: {len(violations)} added raise/log site(s) echo a non-literal message; "
            "use a fixed string or add '# no-echo-ok: <reason>'"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
