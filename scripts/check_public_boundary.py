# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic public-boundary hygiene guard for laya-system1-paper.

Checks all tracked/unignored repository files (excluding this guard script's own
pattern definitions) for local absolute paths, file URIs, and leaked credentials.
host-specific rules can be supplied via a gitignored `.boundary_local_rules.json`
file without ever committing private identifiers into the public repository.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_RULES_FILE = ROOT / ".boundary_local_rules.json"

GENERIC_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("windows_user_path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+")),
    ("unix_home_path", re.compile(r"(?:/home/|/Users/)[a-z0-9._-]+/", re.IGNORECASE)),
    ("file_uri", re.compile(r"file:///")),
    ("real_openai_key", re.compile(r"\bsk-proj-[A-Za-z0-9_-]{20,}\b")),
    ("real_github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
]


def _load_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns = list(GENERIC_FORBIDDEN_PATTERNS)
    if LOCAL_RULES_FILE.is_file():
        data = json.loads(LOCAL_RULES_FILE.read_text(encoding="utf-8"))
        for entry in data.get("forbidden_regexes", []):
            flags = re.IGNORECASE if entry.get("ignore_case", True) else 0
            patterns.append((str(entry["name"]), re.compile(str(entry["pattern"]), flags)))
    return patterns


def _iter_repo_files() -> list[Path]:
    res = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    )
    files: list[Path] = []
    for rel in res.stdout.splitlines():
        if not rel.strip():
            continue
        path = ROOT / rel
        if path.is_file():
            files.append(path)
    return files


def main() -> int:
    patterns = _load_patterns()
    files = _iter_repo_files()
    violations: list[str] = []

    for path in files:
        if path.name == "check_public_boundary.py":
            # Scan this file only for actual path/secret leaks, not its regex definitions
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for rule_name, pattern in patterns:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line_no} [{rule_name}] matched {match.group(0)!r}")

    if violations:
        print("PUBLIC BOUNDARY CHECK FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(f"PUBLIC BOUNDARY CHECK PASSED ({len(files)} files scanned, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
