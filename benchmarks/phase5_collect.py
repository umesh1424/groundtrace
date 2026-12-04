"""Collect matched Phase 5 development features and execute a sealed test protocol."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import statistics
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from athena_verify import (
    ClaimSentenceScore,
    ClaimVerificationConfig,
    EvidenceRetrievalConfig,
    ScoreCalibration,
    verify,
)
from athena_verify.evidence_retrieval import _dense_scores
from athena_verify.nli import batch_compute_nli, get_nli_model
from benchmarks.baseline import DEFAULT_MODEL, DEFAULT_REVISION, hash_file
from benchmarks.datasets import Example, dataset_files, load_halueval, load_ragtruth, split_examples
from benchmarks.phase4_evidence import DENSE_MODEL, LIGHT_NLI, rss_reader, sample

SUPPORT = (0.58, 0.72, 0.86)
CONTRADICTION = (0.80, 0.90)
DATASETS = ("halueval", "ragtruth")
NLI_MODELS = {"halueval": (DEFAULT_MODEL, DEFAULT_REVISION), "ragtruth": LIGHT_NLI}
THREADS = 4
SEED = 42
RESULTS = Path("benchmarks/results")
HISTORICAL = RESULTS / "halueval-test.json"
RAGTRUTH_SMOKE = RESULTS / "ragtruth-test-smoke.json"


def model_manifest() -> dict:
    return {
        "nli": {d: list(model) for d, model in NLI_MODELS.items()},
        "backend": "fp32",
        "dense": list(DENSE_MODEL),
    }


def code_hashes() -> dict[str, str]:
    paths = sorted(Path("athena_verify").rglob("*.py")) + [
        Path("benchmarks/phase5_collect.py"),
        Path("benchmarks/phase5_select.py"),
        Path("benchmarks/datasets.py"),
        Path("benchmarks/phase4_evidence.py"),
        Path("benchmarks/baseline.py"),
    ]
    return {path.as_posix(): hash_file(path) for path in paths}


def environment() -> dict:
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
        parser = "nltk-punkt-tab"
    except LookupError:
        parser = "regex"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "parser": parser,
        "threads": THREADS,
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "sentence-transformers",
                "huggingface-hub",
                "nltk",
                "pydantic",
                "numpy",
                "scikit-learn",
            )
        },
    }


def load(dataset: str) -> tuple[dict[str, list[Example]], dict[str, str]]:
    path = Path("data") / dataset
    loader = load_halueval if dataset == "halueval" else load_ragtruth
    splits, _ = split_examples(loader(path), SEED)
    files = {file.name: hash_file(file) for file in dataset_files(path, dataset)}
    return splits, files


def get_model_paths(dataset: str, *, offline: bool) -> tuple[str, str]:
    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    def snapshot(model: tuple[str, str]) -> str:
        return snapshot_download(
            model[0],
            revision=model[1],
            local_files_only=offline,
            ignore_patterns=["*.bin", "onnx/*", "openvino/*"],
        )

    nli = snapshot(NLI_MODELS[dataset])
    dense = snapshot(DENSE_MODEL)
    return nli, dense


def checkpoint_hashes(nli: str, dense: str) -> dict[str, dict[str, str]]:
    return {
        name: {
            p.relative_to(root).as_posix(): hash_file(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and (p.suffix in {".safetensors", ".json", ".txt", ".model"})
        }
        for name, root in (("nli", Path(nli)), ("dense", Path(dense)))
    }


def reference_profiles(dense_model: str) -> dict[str, ClaimVerificationConfig | None]:
    profiles: dict[str, ClaimVerificationConfig | None] = {"legacy": None}
    for engine in ("atomic", "dense", "hybrid"):
        retrieval = (
            None
            if engine == "atomic"
            else EvidenceRetrievalConfig(method=engine, embedding_model=dense_model)
        )
        for support in SUPPORT:
            for contra in CONTRADICTION:
                profiles[f"{engine}/{support:.2f}/{contra:.2f}"] = ClaimVerificationConfig(
                    retrieval=retrieval, support_threshold=support, contradiction_threshold=contra
                )
    return profiles


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def feature(example: Example, model: str, config: ClaimVerificationConfig | None) -> dict:
    result = verify(
        example.question,
        example.answer,
        list(example.context),
        nli_model=model,
        claim_config=config,
    )
    return {
        "flagged": not result.verification_passed,
        "trust": result.trust_score,
        "empty": not result.sentences,
        "pairs": result.metadata.get("nli_pairs"),
        "risk": result.metadata.get("answer_risk"),
        "claims": [
            {
                "status": claim.status,
                "conflict": claim.conflict,
                "entailment": claim.entailment,
                "contradiction": claim.contradiction,
                "start": claim.start,
                "end": claim.end,
            }
            for s in result.sentences
            if isinstance(s, ClaimSentenceScore)
            for claim in s.claims
        ],
    }


def row_key(example: Example) -> dict:
    return {
        "id": example.id,
        "source_id": example.source_id,
        "pair_id": example.pair_id,
        "gold": example.hallucinated,
    }


def profile_features(
    example: Example, model: str, profiles: dict[str, ClaimVerificationConfig | None]
) -> dict:
    logits = {}
    embeddings = {}

    def nli(pairs, *, model_name, batch_size=32):
        # The model and original text pair identify a reusable FP32 score.
        # Held-out timing uses each public verifier without this cache.
        missing = sorted(
            {pair for pair in pairs if (model_name, pair) not in logits},
            key=lambda pair: (len(pair[0]) + len(pair[1]), pair),
        )
        if missing:
            scores = batch_compute_nli(missing, model_name=model_name, batch_size=batch_size)
            logits.update(
                ((model_name, pair), score) for pair, score in zip(missing, scores, strict=True)
            )
        return [logits[model_name, pair] for pair in pairs]

    def dense_scores(documents, queries, config):
        key = documents, queries, config.embedding_model, config.embedding_revision
        if key not in embeddings:
            embeddings[key] = _dense_scores(documents, queries, config)
        return embeddings[key]

    with (
        patch("athena_verify.core.batch_compute_nli", side_effect=nli),
        patch("athena_verify.atomic.batch_compute_nli", side_effect=nli),
        patch("athena_verify.hybrid.batch_compute_nli", side_effect=nli),
        patch("athena_verify.evidence_retrieval._dense_scores", side_effect=dense_scores),
    ):
        return {name: feature(example, model, config) for name, config in profiles.items()}


def collect(dataset: str, output: Path, *, offline: bool, validation_only: bool = False) -> None:
    splits, files = load(dataset)
    development = sample(splits["development"], 140 if dataset == "halueval" else 12, SEED)
    validation = sample(splits["validation"], 80 if dataset == "halueval" else 8, SEED)
    model, dense = get_model_paths(dataset, offline=offline)
    get_nli_model(model)
    profiles = reference_profiles(dense)
    report: dict[str, Any] = {
        "dataset": dataset,
        "dataset_files": files,
        "environment": environment(),
        "seed": SEED,
        "nli": NLI_MODELS[dataset],
        "nli_backend": "fp32",
        "dense": DENSE_MODEL,
        "test_scored": False,
        "nli_cache": "fp32_model_and_text_pair",
        "complete": False,
        "development": [],
        "validation": [],
    }
    for split, examples in (("development", development), ("validation", validation)):
        if validation_only and split == "development":
            continue
        print(f"{dataset} {split}: {len(examples)} answers", flush=True)
        for idx, example in enumerate(examples, 1):
            values = profile_features(example, model, profiles)
            report[split].append({**row_key(example), "profiles": values})
            if idx % 12 == 0:
                save(output, report)
                print(f"  {idx}/{len(examples)}", flush=True)
        save(output, report)
    report["complete"] = True
    save(output, report)


def test_examples(dataset: str, splits: dict[str, list[Example]], count: int) -> list[Example]:
    if dataset == "ragtruth":
        smoke = json.loads(RAGTRUTH_SMOKE.read_text(encoding="utf-8"))
        seen_sources = {row["source_id"] for row in smoke["predictions"]}
        selected = sample(
            [row for row in splits["test"] if row.source_id not in seen_sources], count, SEED
        )
        if len({row.source_id for row in selected}) != count:
            raise ValueError("RAGTruth test split lacks the required independent source groups")
    else:
        # Read membership only. Historical scores and labels are unused.
        historic = json.loads(HISTORICAL.read_text(encoding="utf-8"))
        ids = {row["id"] for row in historic["predictions"]}
        selected = [row for row in splits["test"] if row.id in ids]
        if len(ids) != 500 or {row.id for row in selected} != ids:
            raise ValueError("the frozen HaluEval sample is incomplete or has changed")
    if len({row.hallucinated for row in selected}) != 2:
        raise ValueError(f"{dataset} test sample lacks both classes")
    return selected


def sealed_test(dataset: str, output: Path, lock_path: Path, *, offline: bool) -> None:
    from benchmarks.phase5_select import report_test

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    fingerprint = lock_path.with_name(f"{lock_path.stem}.sha256.json")
    if json.loads(fingerprint.read_text(encoding="utf-8"))["sha256"] != hash_file(lock_path):
        raise ValueError("the locked configuration was modified")
    if (
        lock["code_sha256"] != code_hashes()
        or lock["environment"] != environment()
        or lock["historical_membership_source_sha256"] != hash_file(HISTORICAL)
        or lock["ragtruth_smoke_membership_source_sha256"] != hash_file(RAGTRUTH_SMOKE)
        or lock["models"] != model_manifest()
    ):
        raise ValueError("evaluation source, environment, or model manifest changed after lock")
    splits, files = load(dataset)
    if files != lock["cohorts"][dataset]["dataset_files"]:
        raise ValueError("dataset hashes changed after lock")
    selected = test_examples(dataset, splits, lock["ragtruth_test_sources"])
    if [row.id for row in selected] != lock["cohorts"][dataset]["test_ids"]:
        raise ValueError("test IDs are not the locked cohort")
    if output.exists():
        raise FileExistsError(f"sealed report already exists: {output}")
    model, dense = get_model_paths(dataset, offline=offline)
    if checkpoint_hashes(model, dense) != lock["checkpoint_files"][dataset]:
        raise ValueError("checkpoint bytes changed after lock")
    get_nli_model(model)
    candidate = lock["selection"]
    legacy_calibration = ScoreCalibration.model_validate(candidate["legacy_calibration"])
    raw_config = candidate["config"]
    if raw_config.get("retrieval"):
        raw_config["retrieval"]["embedding_model"] = dense
    config = ClaimVerificationConfig.model_validate(raw_config)
    read_rss = rss_reader()
    profiles = {}

    # A per-dataset receipt prevents accidentally scoring the test again under a
    # different output filename. Write before the first test inference call.
    receipt = lock_path.with_name(f"{lock_path.stem}.{dataset}.started.json")
    with receipt.open("x", encoding="utf-8") as file:
        json.dump({"lock_sha256": hash_file(lock_path), "dataset": dataset}, file)

    for name, engine in (("locked_candidate", config), ("legacy_reference", None)):
        print(f"{dataset} test {name}: {len(selected)} answers", flush=True)
        done = threading.Event()
        peak = [read_rss()]

        def monitor(stop: threading.Event = done, peak_rss: list[int] = peak) -> None:
            while not stop.wait(0.025):
                peak_rss[0] = max(peak_rss[0], read_rss())

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        rows = []
        try:
            for idx, example in enumerate(selected, 1):
                started = time.perf_counter()
                values = feature(example, model, engine)
                duration = (time.perf_counter() - started) * 1000
                risk = values["risk"]
                rows.append(
                    {
                        **row_key(example),
                        "flagged": values["flagged"],
                        "latency_ms": duration,
                        "probability": (
                            risk["probability"]
                            if risk
                            else legacy_calibration.probability(1 - values["trust"])
                        ),
                        "abstain": risk["outcome"] == "ABSTAIN" if risk else False,
                        "nli_pairs": values["pairs"],
                    }
                )
                if idx % 12 == 0:
                    print(f"  {idx}/{len(selected)}", flush=True)
        finally:
            done.set()
            watcher.join()
        timings = [row["latency_ms"] for row in rows]
        profiles[name] = {
            "predictions": rows,
            "rss_peak_mib": max(peak[0], read_rss()) / 2**20,
            "latency_p50_ms": statistics.median(timings),
            "latency_p95_ms": statistics.quantiles(timings, n=20, method="inclusive")[18],
        }
    report = report_test(profiles, dataset)
    save(
        output,
        {
            **report,
            "lock_sha256": hash_file(lock_path),
            "cohort": files,
            "profiles": profiles,
            "complete": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "test"])
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--lock", type=Path, default=RESULTS / "phase5-lock.json")
    args = parser.parse_args()
    if args.mode == "collect":
        collect(
            args.dataset, args.output, offline=args.offline, validation_only=args.validation_only
        )
    else:
        if args.validation_only:
            parser.error("--validation-only applies to feature collection")
        sealed_test(args.dataset, args.output, args.lock, offline=args.offline)


if __name__ == "__main__":
    main()
