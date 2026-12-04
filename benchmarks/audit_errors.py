"""Export a deterministic development-only sample of false alarms and misses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.baseline import hash_file
from benchmarks.datasets import dataset_files, digest, load_halueval, load_ragtruth


def sample_errors(report: dict, count: int) -> dict[str, list[dict]]:
    if report.get("split") != "development":
        raise ValueError("error analysis requires a development report")
    development_ids = set(report["splits"]["development"])
    rows = report["predictions"]
    if any(row["id"] not in development_ids for row in rows):
        raise ValueError("report contains predictions outside the development split")
    groups = {"false_positive": [], "false_negative": []}
    for row in rows:
        if row["gold"] == row["flagged"]:
            continue
        category = "false_negative" if row["gold"] else "false_positive"
        groups[category].append(row)
    return {
        category: sorted(errors, key=lambda row: digest(f"{report['seed']}:{row['id']}"))[:count]
        for category, errors in groups.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-error-type", type=int, default=12)
    args = parser.parse_args()
    if args.per_error_type <= 0:
        parser.error("--per-error-type must be positive")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    try:
        errors = sample_errors(report, args.per_error_type)
        dataset = report["dataset"]
        if dataset not in {"halueval", "ragtruth"}:
            raise ValueError("unknown dataset")
        paths = dataset_files(args.data_dir, dataset)
        if {path.name: hash_file(path) for path in paths} != report["dataset_files"]:
            raise ValueError("dataset files do not match the benchmark report")
        examples = (load_halueval if dataset == "halueval" else load_ragtruth)(args.data_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    by_id = {example.id: example for example in examples}
    output = {}
    for category, rows in errors.items():
        output[category] = [
            {
                **row,
                "question": by_id[row["id"]].question,
                "answer": by_id[row["id"]].answer,
                "context": by_id[row["id"]].context,
                "diagnosis": None,
            }
            for row in rows
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
