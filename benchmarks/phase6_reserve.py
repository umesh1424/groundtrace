"""Reserve fresh Phase 6 source groups without scoring or exporting test labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.datasets import digest, normalize
from benchmarks.phase4_evidence import sample
from benchmarks.phase5_collect import DATASETS, RESULTS, SEED, load, save
from benchmarks.phase5_select import read

HISTORY = {
    "halueval": ("halueval-test.json", "phase5-halueval-test.json"),
    "ragtruth": ("ragtruth-test-smoke.json", "phase5-ragtruth-test.json"),
}


def keys(row):
    return {
        ("source", row.source_id),
        ("question", digest(normalize(row.question))),
        ("evidence", digest(normalize(" ".join(row.context)))),
    }


def seen_ids(payload):
    if isinstance(payload, dict):
        for row in payload.get("predictions", []):
            yield row["id"]
        for profile in payload.get("profiles", {}).values():
            yield from seen_ids(profile)


def reserve(dataset: str, count: int, output: Path) -> None:
    splits, files = load(dataset)
    history = {name: set(seen_ids(read(RESULTS / name))) for name in HISTORY[dataset]}
    if not all(history.values()):
        raise ValueError("a historical test manifest contains no answer IDs")
    excluded = set().union(*history.values())
    test = splits["test"]
    if excluded - {row.id for row in test}:
        raise ValueError("historical test IDs do not match the current split")
    keyed = [(row, keys(row)) for row in test]
    seen = set().union(*(key for row, key in keyed if row.id in excluded))
    while True:
        expanded = seen.union(*(key for _, key in keyed if key & seen))
        if expanded == seen:
            break
        seen = expanded
    cohort = sample([row for row, key in keyed if not key & seen], count, SEED)
    ids = sorted(row.id for row in cohort)
    if len({row.source_id for row in cohort}) != count:
        raise ValueError("insufficient previously unseen test sources")
    if output.exists():
        raise FileExistsError(output)
    save(
        output,
        {
            "dataset": dataset,
            "dataset_files": files,
            "seed": SEED,
            "historical_exclusion_counts": {name: len(values) for name, values in history.items()},
            "source_count": count,
            "answer_count": len(ids),
            "answer_membership_sha256": digest("\n".join(ids)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, required=True)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("group count must be positive")
    reserve(args.dataset, args.groups, args.output)
