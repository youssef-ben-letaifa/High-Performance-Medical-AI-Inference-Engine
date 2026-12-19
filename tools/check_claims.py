"""Verify that numeric claims in docs/paper reference docs/EVIDENCE_LEDGER.jsonl IDs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "docs" / "EVIDENCE_LEDGER.jsonl"
DEFAULT_TARGETS = [
    ROOT / "docs" / "PARITY_REPORT.md",
    ROOT / "docs" / "BENCHMARK_REPORT.md",
    ROOT / "README.md",
]

# Match percentage or latency/memory measurement claims not inside code fences
CLAIM_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|ms|s\b|us\b|ns\b|MiB|GiB|MB|GB|slices/s|×|x\b)"
)
LEDGER_ID_RE = re.compile(r"\bL-[A-Z0-9]+-[0-9]+\b")


def load_ledger_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if "id" not in obj:
            raise ValueError(f"Ledger line {line_no} missing 'id'")
        ids.add(str(obj["id"]))
    return ids


def check_file(path: Path, valid_ids: set[str]) -> list[str]:
    if not path.exists():
        return []
    errors: list[str] = []
    in_fence = False
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or stripped.startswith("#") or stripped.startswith("!["):
            continue
        # Check referenced IDs exist
        referenced = LEDGER_ID_RE.findall(line)
        for ref in referenced:
            if ref not in valid_ids:
                errors.append(f"{path.relative_to(ROOT)}:{line_no}: unknown ledger id '{ref}'")
        # Check measurement claims cite a ledger ID (ignore lines marked TBD/NOT RUN/margin/spec)
        if any(tok in line for tok in ("TBD", "NOT RUN", "margin", "spec")):
            continue
        if CLAIM_RE.search(line) and not referenced:
            errors.append(
                f"{path.relative_to(ROOT)}:{line_no}: numeric claim without ledger id: {line.strip()[:100]}"
            )
    return errors


def main(argv: list[str]) -> int:
    valid_ids = load_ledger_ids(LEDGER_PATH)
    targets = [Path(a).resolve() for a in argv[1:]] if len(argv) > 1 else DEFAULT_TARGETS
    all_errors: list[str] = []
    for target in targets:
        all_errors.extend(check_file(target, valid_ids))
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        print(f"FAILED: {len(all_errors)} claim-check issue(s)", file=sys.stderr)
        return 1
    print(f"OK: {len(valid_ids)} ledger ids loaded; {len(targets)} target file(s) checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
