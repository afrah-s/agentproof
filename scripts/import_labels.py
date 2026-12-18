"""Validate a human-filled labeling CSV and write data/judge_labels.jsonl."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentproof.judge.models import ALL_FINDING_CATEGORIES, LabeledExample

_CATEGORY_SPLIT_RE = re.compile(r"[,;]+")


def _parse_bool(raw: str) -> bool:
    """Parse strictly ``'true'`` or ``'false'`` (case-insensitive, trimmed)."""
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    raise ValueError(
        f"Invalid has_problem value {raw!r}; expected 'true' or 'false' (blank not allowed)."
    )


def _parse_categories(raw: str) -> list[str]:
    """Parse comma- or semicolon-separated finding categories."""
    if not raw.strip():
        return []
    cats = [part.strip() for part in _CATEGORY_SPLIT_RE.split(raw) if part.strip()]
    unknown = sorted({c for c in cats if c not in ALL_FINDING_CATEGORIES})
    if unknown:
        valid = ", ".join(sorted(ALL_FINDING_CATEGORIES))
        raise ValueError(
            f"Unknown category(ies): {unknown}. Valid categories: {valid}."
        )
    # Preserve order while deduplicating.
    return list(dict.fromkeys(cats))


def _load_drafts(draft_path: Path) -> dict[str, dict[str, Any]]:
    """Load draft traces indexed by ``id``."""
    if not draft_path.is_file():
        raise FileNotFoundError(f"Draft traces file not found: {draft_path}")
    drafts: dict[str, dict[str, Any]] = {}
    with draft_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            rid = record["id"]
            if rid in drafts:
                raise ValueError(f"Duplicate id '{rid}' on line {line_no} of {draft_path}.")
            drafts[rid] = record
    return drafts


def import_labels(csv_path: Path, draft_path: Path, out_path: Path) -> int:
    """Validate every CSV row through ``LabeledExample`` and write JSONL output."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Filled CSV file not found: {csv_path}")

    drafts = _load_drafts(draft_path)
    examples: list[LabeledExample] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_cols = {"id", "split", "has_problem", "categories", "notes"}
        fieldnames = set(reader.fieldnames or [])
        missing_cols = sorted(required_cols - fieldnames)
        if missing_cols:
            raise ValueError(f"CSV is missing required column(s): {missing_cols}.")

        for row_num, row in enumerate(reader, start=2):
            rid = (row.get("id") or "").strip()
            if not rid:
                errors.append(f"Row {row_num}: blank id.")
                continue
            if rid in seen_ids:
                errors.append(f"Row {row_num} ({rid}): duplicate id.")
                continue
            seen_ids.add(rid)

            draft = drafts.get(rid)
            if draft is None:
                errors.append(f"Row {row_num} ({rid}): id not found in {draft_path}.")
                continue

            csv_split = (row.get("split") or "").strip()
            if csv_split != draft["split"]:
                errors.append(
                    f"Row {row_num} ({rid}): split '{csv_split}' does not match draft "
                    f"split '{draft['split']}'."
                )
                continue

            try:
                has_problem = _parse_bool(row.get("has_problem") or "")
                categories = _parse_categories(row.get("categories") or "")
                example = LabeledExample.model_validate(
                    {
                        "id": rid,
                        "case": draft["case"],
                        "trace": draft["trace"],
                        "has_problem": has_problem,
                        "categories": categories,
                        "split": draft["split"],
                        "notes": (row.get("notes") or "").strip(),
                    }
                )
            except (ValueError, ValidationError) as exc:
                errors.append(f"Row {row_num} ({rid}): {exc}")
                continue

            examples.append(example)

    missing_from_csv = sorted(set(drafts) - seen_ids)
    if missing_from_csv:
        errors.append(
            f"Missing {len(missing_from_csv)} draft id(s) from CSV: "
            f"{missing_from_csv[:10]}{'...' if len(missing_from_csv) > 10 else ''}"
        )

    if errors:
        error_text = "\n".join(f"  - {err}" for err in errors)
        raise ValueError(
            f"Refusing to write {out_path} because {len(errors)} validation error(s) occurred:\n"
            f"{error_text}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(example.model_dump_json() for example in examples) + "\n",
        encoding="utf-8",
    )
    return len(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("labels_sheet.csv"),
        help="Path to your filled CSV labeling worksheet.",
    )
    parser.add_argument(
        "--draft",
        type=Path,
        default=Path("data/judge_traces_draft.jsonl"),
        help="Path to blind draft traces JSONL.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/judge_labels.jsonl"),
        help="Destination validated labels JSONL path.",
    )
    args = parser.parse_args()
    try:
        count = import_labels(args.csv, args.draft, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Validated and wrote {count} labeled examples to {args.out}")


if __name__ == "__main__":
    main()
