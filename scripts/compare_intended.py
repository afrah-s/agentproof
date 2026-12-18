"""Compare final human labels against private intended labels after labeling."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentproof.judge.calibration import cohen_kappa
from agentproof.judge.eval_run import load_labeled_examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--human",
        type=Path,
        default=Path("data/judge_labels.jsonl"),
        help="Path to human-assigned labels JSONL.",
    )
    parser.add_argument(
        "--intended",
        type=Path,
        default=Path("private/intended_labels.jsonl"),
        help="Path to private intended labels JSONL.",
    )
    args = parser.parse_args()

    human_map = {ex.id: ex for ex in load_labeled_examples(args.human)}
    intended_map = {ex.id: ex for ex in load_labeled_examples(args.intended)}

    shared_ids = sorted(set(human_map) & set(intended_map))
    only_human = sorted(set(human_map) - set(intended_map))
    only_intended = sorted(set(intended_map) - set(human_map))

    if only_human:
        print(f"Only in human file ({len(only_human)}): {only_human}")
    if only_intended:
        print(f"Only in intended file ({len(only_intended)}): {only_intended}")

    human_flags = [human_map[i].has_problem for i in shared_ids]
    intended_flags = [intended_map[i].has_problem for i in shared_ids]
    exact_agree = sum(
        1 for h, t in zip(human_flags, intended_flags, strict=True) if h == t
    )
    kappa = cohen_kappa(human_flags, intended_flags)
    kappa_str = "N/A" if kappa is None else f"{kappa:.3f}"

    if shared_ids:
        pct = exact_agree / len(shared_ids) * 100
        print(
            f"Compared {len(shared_ids)} examples: "
            f"binary agreement={exact_agree}/{len(shared_ids)} "
            f"({pct:.1f}%), kappa={kappa_str}"
        )
    else:
        print("No shared example IDs to compare.")

    disagreements = [
        i
        for i in shared_ids
        if human_map[i].has_problem != intended_map[i].has_problem
        or set(human_map[i].categories) != set(intended_map[i].categories)
    ]
    if not disagreements:
        print("No disagreements.")
        return

    print(f"\nDisagreements ({len(disagreements)}):")
    for eid in disagreements:
        h = human_map[eid]
        t = intended_map[eid]
        flag_note = "BINARY" if h.has_problem != t.has_problem else "CATEGORIES"
        print(
            f"- {eid} [{h.split}] ({flag_note}): "
            f"human={h.has_problem} {h.categories} | "
            f"intended={t.has_problem} {t.categories} | "
            f"human_notes={h.notes!r} | intended_notes={t.notes!r}"
        )


if __name__ == "__main__":
    main()
