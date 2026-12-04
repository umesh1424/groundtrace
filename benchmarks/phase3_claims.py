"""Compare atomic verifier components on development and calibrate on validation only."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import statistics
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

from athena_verify import ClaimVerificationConfig, verify
from athena_verify.core import _build_context_units
from athena_verify.nli import batch_compute_nli
from athena_verify.parser import split_sentences
from benchmarks.baseline import DEFAULT_MODEL, DEFAULT_REVISION, git_value, hash_file, metrics
from benchmarks.datasets import Example, dataset_files, digest, load_halueval, split_examples

SUPPORT_THRESHOLDS = (0.55, 0.62, 0.68, 0.72, 0.78, 0.85, 0.92)
CONTRADICTION_THRESHOLDS = (0.90, 0.85, 0.95)


def run(
    rows: list[Example], model: str, config: ClaimVerificationConfig | None
) -> tuple[list[dict], dict]:
    predictions = []
    for idx, row in enumerate(rows, 1):
        start = time.perf_counter()
        result = verify(
            row.question, row.answer, list(row.context), nli_model=model, claim_config=config
        )
        latency = (time.perf_counter() - start) * 1000
        nli_pairs = result.metadata.get("nli_pairs")
        if nli_pairs is None:
            units, _, _ = _build_context_units(list(row.context))
            nli_pairs = len(units) * len(split_sentences(row.answer))
        predictions.append(
            {
                "id": row.id,
                "pair_id": row.pair_id,
                "flagged": not result.verification_passed,
                "gold": row.hallucinated,
                "latency_ms": latency,
                "nli_pairs": nli_pairs,
            }
        )
        if idx % 20 == 0:
            print(f"  {idx}/{len(rows)}", flush=True)
    duration = sorted(row["latency_ms"] for row in predictions)
    summary = metrics(predictions)
    summary["latency_p50_ms"] = statistics.median(duration)
    summary["latency_p95_ms"] = statistics.quantiles(duration, n=20, method="inclusive")[18]
    summary["nli_pairs_mean"] = statistics.mean(row["nli_pairs"] for row in predictions)
    return predictions, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development-pairs", type=int, default=40)
    parser.add_argument("--validation-pairs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if min(args.development_pairs, args.validation_pairs) < 2 or args.threads < 1:
        parser.error("use at least two pairs per split and at least one thread")

    split, _ = split_examples(load_halueval(args.data_dir), args.seed)

    def select(name: str, count: int) -> list[Example]:
        candidates = split[name]
        ids = set(
            sorted(
                {row.source_id for row in candidates},
                key=lambda source: digest(f"{args.seed}:{source}"),
            )[:count]
        )
        return [row for row in candidates if row.source_id in ids]

    development = select("development", args.development_pairs)
    validation = select("validation", args.validation_pairs)

    import torch
    from huggingface_hub import snapshot_download

    from athena_verify.nli import get_nli_model

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model = snapshot_download(
        DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        local_files_only=args.offline,
        ignore_patterns=["*.bin", "onnx/*", "openvino/*"],
    )
    get_nli_model(model)
    profiles = {
        "legacy": None,
        "full": ClaimVerificationConfig(),
        "without_question_reconstruction": ClaimVerificationConfig(question_reconstruction=False),
        "without_compound_splitting": ClaimVerificationConfig(split_compounds=False),
        "without_consistency_checks": ClaimVerificationConfig(consistency_checks=False),
        "claim_nli_only_without_reconstruction_or_splitting": ClaimVerificationConfig(
            question_reconstruction=False, split_compounds=False, consistency_checks=False
        ),
    }
    cache: dict[tuple[str, str], tuple[float, float]] = {}

    def cached_scores(pairs, *, model_name, batch_size):
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in cache))
        if missing:
            scores = batch_compute_nli(missing, model_name=model_name, batch_size=batch_size)
            cache.update(zip(missing, scores, strict=True))
        return [cache[pair] for pair in pairs]

    development_results = {}
    development_rows = {}
    for name, config in profiles.items():
        print(f"Development {name}", flush=True)
        if name in ("legacy", "full"):
            predictions, summary = run(development, model, config)
        else:
            with patch("athena_verify.atomic.batch_compute_nli", side_effect=cached_scores):
                predictions, summary = run(development, model, config)
        if name not in ("legacy", "full"):
            # Cached ablations share model work and cannot measure end-to-end latency.
            summary.pop("latency_p50_ms")
            summary.pop("latency_p95_ms")
        development_rows[name] = predictions
        development_results[name] = summary

    cache.clear()
    print("Validation legacy", flush=True)
    validation_legacy, validation_legacy_metrics = run(validation, model, None)
    validation_results = {}
    validation_rows = {}
    for support, contradiction in product(SUPPORT_THRESHOLDS, CONTRADICTION_THRESHOLDS):
        key = f"{support:.2f}/{contradiction:.2f}"
        print(f"Validation support/contradiction thresholds {key}", flush=True)
        config = ClaimVerificationConfig(
            support_threshold=support, contradiction_threshold=contradiction
        )
        with patch("athena_verify.atomic.batch_compute_nli", side_effect=cached_scores):
            predictions, summary = run(validation, model, config)
        summary.pop("latency_p50_ms")
        summary.pop("latency_p95_ms")
        validation_results[key] = {
            **summary,
            "support_threshold": support,
            "contradiction_threshold": contradiction,
        }
        validation_rows[key] = predictions

    ceiling = validation_legacy_metrics["false_positive_rate"] + 0.02
    eligible = [
        t for t, result in validation_results.items() if result["false_positive_rate"] <= ceiling
    ]
    recall_floor = max(0.80, validation_legacy_metrics["recall"])
    preserves_recall = [t for t in eligible if validation_results[t]["recall"] >= recall_floor]
    # Prefer the lowest FPR among points preserving recall. If none qualify,
    # show the strongest F1 candidate under the FPR ceiling as a trade-off.
    selected = (
        min(
            preserves_recall,
            key=lambda t: (
                validation_results[t]["false_positive_rate"],
                -validation_results[t]["f1"],
            ),
        )
        if preserves_recall
        else max(
            eligible,
            key=lambda t: (
                validation_results[t]["f1"],
                validation_results[t]["recall"],
                -validation_results[t]["false_positive_rate"],
            ),
        )
        if eligible
        else None
    )
    report = {
        "protocol": {
            "seed": args.seed,
            "model": DEFAULT_MODEL,
            "model_revision": DEFAULT_REVISION,
            "dataset_revision": git_value(args.data_dir, "rev-parse", "HEAD"),
            "dataset_sha256": hash_file(dataset_files(args.data_dir, "halueval")[0]),
            "code_revision": git_value(Path.cwd(), "rev-parse", "HEAD"),
            "code_hashes": {
                str(path): hash_file(path) for path in sorted(Path("athena_verify").rglob("*.py"))
            },
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            "threads": args.threads,
            "development_pairs": args.development_pairs,
            "validation_pairs": args.validation_pairs,
        },
        "development": {"metrics": development_results, "predictions": development_rows},
        "validation": {
            "legacy": validation_legacy_metrics,
            "legacy_predictions": validation_legacy,
            "sweep": validation_results,
            "selected_thresholds": selected,
            "selected_support_threshold": validation_results[selected]["support_threshold"]
            if selected is not None
            else None,
            "selected_contradiction_threshold": validation_results[selected][
                "contradiction_threshold"
            ]
            if selected is not None
            else None,
            "selected_meets_recall_floor": selected in preserves_recall,
            "recall_floor": recall_floor,
            "selected_predictions": validation_rows.get(selected),
            "fpr_ceiling": ceiling,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "development": development_results,
                "validation": report["validation"]["sweep"],
                "selected": selected,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
