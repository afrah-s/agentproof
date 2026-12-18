"""Export blind draft traces from JSONL to a blank CSV labeling worksheet."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

CSV_COLUMNS = [
    "id",
    "split",
    "input",
    "tool_steps",
    "final_answer",
    "has_problem",
    "categories",
    "notes",
]


def format_tool_steps(steps: list[dict[str, Any]]) -> str:
    """Render trace steps as a compact, readable multiline summary for reviewers."""
    if not steps:
        return "(none)"
    lines: list[str] = []
    for step in steps:
        idx = step.get("index", "?")
        call = step.get("tool_call")
        if not call:
            lines.append(f"[step {idx}] (no tool call)")
        else:
            name = call.get("name", "?")
            args = json.dumps(call.get("args", {}), sort_keys=True, ensure_ascii=False)
            error = call.get("error")
            output = call.get("output")
            if output is not None and error:
                result = f"{json.dumps(output, sort_keys=True, ensure_ascii=False)} | ERROR: {error}"
            elif error:
                result = f"ERROR: {error}"
            else:
                result = json.dumps(output, sort_keys=True, ensure_ascii=False)
            lines.append(f"[step {idx}] {name}({args}) -> {result}")
        thought = step.get("thought")
        if thought:
            lines.append(f"  thought: {thought}")
    return "\n".join(lines)


def export_label_sheet(draft_path: Path, csv_path: Path) -> int:
    """Write ``csv_path`` with blank ``has_problem``, ``categories``, and ``notes``."""
    if not draft_path.is_file():
        raise FileNotFoundError(f"Draft traces file not found: {draft_path}")

    rows: list[dict[str, str]] = []
    with draft_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "has_problem" in record or "categories" in record:
                raise ValueError(
                    f"Draft file line {line_no} contains label fields; expected blind traces."
                )
            rows.append(
                {
                    "id": record["id"],
                    "split": record["split"],
                    "input": record["case"]["input"],
                    "tool_steps": format_tool_steps(record["trace"].get("steps", [])),
                    "final_answer": record["trace"]["final_answer"],
                    "has_problem": "",
                    "categories": "",
                    "notes": "",
                }
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft",
        type=Path,
        default=Path("data/judge_traces_draft.jsonl"),
        help="Path to blind draft traces JSONL.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labels_sheet.csv"),
        help="Destination CSV worksheet path.",
    )
    args = parser.parse_args()
    count = export_label_sheet(args.draft, args.out)
    print(f"Exported {count} unlabeled traces to {args.out}")


if __name__ == "__main__":
    main()
