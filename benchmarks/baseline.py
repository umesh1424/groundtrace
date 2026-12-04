"""Run the unchanged verifier and save answer-level predictions and provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from benchmarks.datasets import dataset_files, digest, load_halueval, load_ragtruth, split_examples

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-base"
DEFAULT_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


def metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot evaluate an empty set")
    tp = sum(row["gold"] and row["flagged"] for row in rows)
    fp = sum(not row["gold"] and row["flagged"] for row in rows)
    fn = sum(row["gold"] and not row["flagged"] for row in rows)
    tn = len(rows) - tp - fp - fn

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    result = {
        "answers": len(rows),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": (tp + tn) / len(rows),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }
    pairs: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["pair_id"]:
            pairs[row["pair_id"]].append(row)
    if pairs:
        if any(sorted(row["gold"] for row in pair) != [False, True] for pair in pairs.values()):
            raise ValueError("each pair must contain one faithful and one hallucinated answer")
        result["pair_accuracy"] = sum(
            all(row["gold"] == row["flagged"] for row in pair) for pair in pairs.values()
        ) / len(pairs)
        result["pairs"] = len(pairs)
    return result


def git_value(directory: Path, *command: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(directory), *command], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def hash_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate(examples, verify, *, model: str, threshold: float) -> list[dict]:
    results = []
    for index, example in enumerate(examples, 1):
        started = time.perf_counter()
        result = verify(
            question=example.question,
            answer=example.answer,
            context=list(example.context),
            nli_model=model,
            trust_threshold=threshold,
        )
        results.append(
            {
                "id": example.id,
                "source_id": example.source_id,
                "pair_id": example.pair_id,
                "gold": example.hallucinated,
                "flagged": not result.verification_passed,
                "trust_score": result.trust_score,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "sentences": [sentence.model_dump() for sentence in result.sentences],
                "gold_spans": example.gold_spans,
            }
        )
        if index % 50 == 0:
            print(f"Evaluated {index}/{len(examples)} answers", flush=True)
    return results


def main(dataset: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument("dataset", choices=["halueval", "ragtruth"])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subset", choices=["qa"], default="qa")
    parser.add_argument("--split", choices=["development", "validation", "test"], default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-threshold", type=float, default=0.70)
    parser.add_argument("--nli-model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision")
    parser.add_argument("--offline", action="store_true", help="Use a cached model revision")
    parser.add_argument("--limit", type=int, default=0, help="Maximum source IDs; 0 means all")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    dataset = dataset or args.dataset
    output = args.output or Path(f"benchmarks/results/{dataset}-{args.split}.json")
    if args.limit < 0 or args.threads < 1 or not 0 <= args.trust_threshold <= 1:
        parser.error("require limit >= 0, threads >= 1 and trust threshold in [0, 1]")
    try:
        files = dataset_files(args.data_dir, dataset)
        examples = (load_halueval if dataset == "halueval" else load_ragtruth)(args.data_dir)
        if dataset == "ragtruth" and not any(row.official_split == "test" for row in examples):
            raise ValueError("RAGTruth QA data must include the official test split")
        splits, excluded = split_examples(examples, args.seed)
        selected = splits[args.split]
        if args.limit:
            sources = sorted(
                {example.source_id for example in selected},
                key=lambda source: digest(f"{args.seed}:{source}"),
            )[: args.limit]
            source_ids = set(sources)
            selected = [example for example in selected if example.source_id in source_ids]
        if not selected or len({example.hallucinated for example in selected}) != 2:
            raise ValueError(f"{args.split} selection must contain both answer classes")
    except (ValueError, OSError) as error:
        parser.error(str(error))

    import nltk
    import numpy
    import torch
    from huggingface_hub import snapshot_download

    from athena_verify import verify
    from athena_verify.nli import get_nli_model, resolve_nli_model

    random.seed(args.seed)
    numpy.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model_id = resolve_nli_model(args.nli_model)
    revision = args.model_revision or (DEFAULT_REVISION if model_id == DEFAULT_MODEL else "main")
    ignore_patterns = ["onnx/*", "openvino/*", "*.h5", "*.ot", "*.msgpack"]
    if model_id == DEFAULT_MODEL:
        ignore_patterns.append("*.bin")
    snapshot = Path(
        snapshot_download(
            model_id,
            revision=revision,
            local_files_only=args.offline,
            ignore_patterns=ignore_patterns,
        )
    )
    model = str(snapshot)
    # Warm the model before recording per-answer inference latency.
    get_nli_model(model)
    try:
        nltk.data.find("tokenizers/punkt_tab")
        parser_backend = "nltk-punkt-tab"
    except LookupError:
        parser_backend = "regex"
    rows = evaluate(selected, verify, model=model, threshold=args.trust_threshold)
    report = {
        "dataset": dataset,
        "split": args.split,
        "source_limit": args.limit,
        "seed": args.seed,
        "trust_threshold": args.trust_threshold,
        "model": {"id": model_id, "revision": snapshot.name},
        "dataset_revision": git_value(files[0].parent, "rev-parse", "HEAD")
        if any(
            (parent / ".git").exists()
            for parent in (files[0].parent, files[0].parent.parent)
            if parent.resolve() != Path.cwd()
        )
        else None,
        "dataset_files": {path.name: hash_file(path) for path in files},
        "code_revision": git_value(Path.cwd(), "rev-parse", "HEAD"),
        "code_status": git_value(Path.cwd(), "status", "--short"),
        "code_files": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in (Path("athena_verify"), Path("benchmarks"))
            for path in sorted(directory.rglob("*.py"))
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": str(getattr(get_nli_model(model), "device", "unknown")),
        "torch_threads": args.threads,
        "parser_backend": parser_backend,
        "dependencies": {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
        },
        "splits": {name: [example.id for example in split] for name, split in splits.items()},
        "excluded_cross_split_ids": excluded,
        "metrics": metrics(rows),
        "predictions": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
