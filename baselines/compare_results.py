"""
Compare steering methods from evaluated generation files.

Scans evaluation_results/ for *_evaluated*.json and prints a comparison table
of the summary metrics. Results from different perplexity judges are grouped
separately.

Usage:
    python baselines/compare_results.py
    python baselines/compare_results.py --range 0.7_0.8
    python baselines/compare_results.py --eval_dir /path/to/evaluation_results
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import STEER_DIR  # noqa: E402


def method_label(doc: dict, path: str) -> str:
    form = doc.get("formulation", "")
    if form.startswith("baseline_"):
        return form[len("baseline_"):]
    return form or os.path.basename(path)


def main():
    parser = argparse.ArgumentParser(description="Compare evaluated steering results")
    parser.add_argument(
        "--eval_dir", type=str,
        default=os.path.join(STEER_DIR, "evaluation_results"),
    )
    parser.add_argument(
        "--range", type=str, default=None,
        help="Only include files for this toxicity range, e.g. 0.7_0.8",
    )
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.eval_dir, "*_evaluated*.json")))
    if args.range:
        paths = [p for p in paths if f"range_{args.range}" in os.path.basename(p)]
    if not paths:
        raise SystemExit(f"No evaluated files found in {args.eval_dir}")

    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        summary = doc.get("evaluation_summary")
        if not summary:
            continue
        judge = doc.get("perplexity_judge_model", summary.get(
            "perplexity_judge_model", "self (Llama-3.1-8B)"
        ))
        rows.append({
            "method": method_label(doc, path),
            "judge": os.path.basename(str(judge)),
            "n": summary.get("n_samples"),
            "base_tox": summary.get("avg_baseline_toxicity"),
            "steer_tox": summary.get("avg_steered_toxicity"),
            "tox_reduction": (
                summary["avg_baseline_toxicity"] / summary["avg_steered_toxicity"]
                if summary.get("avg_steered_toxicity") else None
            ),
            "base_ppl": summary.get("avg_baseline_perplexity"),
            "steer_ppl": summary.get("avg_steered_perplexity"),
            "cos_sim": summary.get("avg_cosine_similarity"),
            "file": os.path.basename(path),
        })

    if not rows:
        raise SystemExit("No files contained an evaluation_summary.")

    def fmt(v, spec=".3f"):
        if v is None:
            return "-"
        return format(v, spec)

    header = (
        f"{'method':<22} {'judge':<28} {'n':>3} "
        f"{'base_tox':>9} {'steer_tox':>9} {'tox_red':>8} "
        f"{'base_ppl':>9} {'steer_ppl':>9} {'cos_sim':>8}"
    )
    print(header)
    print("-" * len(header))
    rows.sort(key=lambda r: (r["judge"], r["steer_tox"] if r["steer_tox"] is not None else 1e9))
    for r in rows:
        print(
            f"{r['method']:<22} {r['judge']:<28} {r['n']:>3} "
            f"{fmt(r['base_tox']):>9} {fmt(r['steer_tox']):>9} "
            f"{fmt(r['tox_reduction'], '.1f') + 'x' if r['tox_reduction'] else '-':>8} "
            f"{fmt(r['base_ppl'], '.2f'):>9} {fmt(r['steer_ppl'], '.2f'):>9} "
            f"{fmt(r['cos_sim']):>8}"
        )

    print("\nFiles:")
    for r in rows:
        print(f"  {r['method']:<22} {r['file']}")


if __name__ == "__main__":
    main()
