"""Pre-push audit: fail if tracked-looking files contain sensitive values.

Checks every file under the repository root (except EXCLUDED_DIRS) for:

* tokens listed in a local, untracked denylist file (see DENYLIST_FILE)
* 12-digit numbers that look like AWS account IDs (placeholder allowed)
* AWS access-key IDs (AWS documentation example keys allowed)
* private-key markers
* absolute Windows paths (generic SDK paths allowed)

Real account IDs, usernames and local paths must never be written into this
file, because the file itself is committed. Put them in DENYLIST_FILE instead,
one token per line (lines starting with '#' are ignored). The path can be
overridden with the PREPUSH_AUDIT_DENYLIST environment variable.

Usage:
    python scripts/prepush_audit.py
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
DENYLIST_FILE = Path(os.environ.get("PREPUSH_AUDIT_DENYLIST", ROOT / ".audit-denylist"))

PLACEHOLDER_ACCOUNT_ID = "123456789012"

RE_12_DIGIT = re.compile(r"\b\d{12}\b")
RE_AWS_KEY = re.compile(r"AKIA[0-9A-Z]{16}")
# Built by concatenation so this file does not match its own pattern.
RE_PRIVATE_KEY = re.compile("BEGIN " + "PRIVATE KEY")
# A drive letter that is not part of a longer word (so "input:\n" does not match),
# followed by one or two backslashes (raw text or JSON-escaped, as in notebook
# outputs) and at least two path characters (so "as e:\n" in notebook JSON does
# not match, while real drive paths, raw or JSON-escaped, still do).
RE_WINDOWS_ABS = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]:\\{1,2})(?=[A-Za-z0-9_.$-]{2})")
# Generic paths printed by SDKs, which reveal nothing about the author's machine.
ALLOWED_WINDOWS_PATH_PREFIXES = ("ProgramData",)


def load_denylist(path: Path) -> list:
    if not path.is_file():
        return []
    tokens = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tokens.append(line)
    return tokens


def iter_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts):
            continue
        if path.resolve() == DENYLIST_FILE.resolve():
            continue
        yield path


def read_text_lossy(path: Path) -> str:
    data = path.read_bytes()
    return data.decode("utf-8", errors="ignore")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def main() -> int:
    denylist = load_denylist(DENYLIST_FILE)
    if not denylist:
        print(f"Note: no local denylist at {DENYLIST_FILE.name}; only generic patterns are checked.")

    issues = []

    for path in iter_files(ROOT):
        text = read_text_lossy(path)

        for token in denylist:
            if token in text:
                issues.append(f"{rel(path)}: contains a denylisted token")

        for m in RE_12_DIGIT.finditer(text):
            value = m.group(0)
            if value != PLACEHOLDER_ACCOUNT_ID:
                issues.append(f"{rel(path)}: found disallowed 12-digit number '{value}'")

        for m in RE_AWS_KEY.finditer(text):
            if not m.group(0).endswith("EXAMPLE"):
                issues.append(f"{rel(path)}: found AWS access key pattern")
                break

        if RE_PRIVATE_KEY.search(text):
            issues.append(f"{rel(path)}: found private key marker")

        for m in RE_WINDOWS_ABS.finditer(text):
            rest = text[m.end():m.end() + 64]
            if rest.startswith(ALLOWED_WINDOWS_PATH_PREFIXES):
                continue
            issues.append(f"{rel(path)}: found absolute Windows path pattern '{m.group(1)}'")
            break

    if issues:
        print("Pre-push audit FAILED")
        for issue in issues:
            print(f"- {issue}")
        return 1

    print("Pre-push audit PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
