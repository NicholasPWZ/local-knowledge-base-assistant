"""
Run the evaluation pipeline from the command line.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --cases data/eval_cases.json --top-k 3
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.eval.evaluator import EvalCase, evaluate, print_report


def load_cases(path: Path) -> list[EvalCase]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [
        EvalCase(
            question=item["question"],
            expected_keywords=item.get("expected_keywords", []),
            relevant_chunk_ids=item.get("relevant_chunk_ids", []),
        )
        for item in raw
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("data/eval_cases.json"),
        help="Path to the JSON file with eval cases.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve per question.",
    )
    args = parser.parse_args()

    if not args.cases.exists():
        print(f"Eval cases file not found: {args.cases}")
        sys.exit(1)

    cases = load_cases(args.cases)
    print(f"Loaded {len(cases)} eval cases from {args.cases}")

    results = evaluate(cases, top_k=args.top_k)
    print_report(results)


if __name__ == "__main__":
    main()
