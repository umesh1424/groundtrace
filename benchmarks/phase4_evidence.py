"""Run Phase 4 development and validation comparisons without scoring test data."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify
from athena_verify.core import _build_context_units
from athena_verify.evidence_retrieval import retrieve, source_passages
from athena_verify.nli import batch_compute_nli, get_nli_model
from athena_verify.parser import split_sentences
from benchmarks.baseline import DEFAULT_MODEL, DEFAULT_REVISION, git_value, hash_file, metrics
from benchmarks.datasets import (
    Example,
    dataset_files,
    digest,
    load_halueval,
    load_ragtruth,
    split_examples,
)

LIGHT_NLI = ("cross-encoder/nli-MiniLM2-L6-H768", "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d")
DENSE_MODEL = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
JUDGE_MODEL = ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab")


def sample(rows: list[Example], limit: int, seed: int) -> list[Example]:
    """Sample source IDs deterministically and retain all paired or grouped responses."""
    chosen = set(
        sorted({row.source_id for row in rows}, key=lambda source: digest(f"{seed}:{source}"))[
            :limit
        ]
    )
    return [row for row in rows if row.source_id in chosen]


def windows_rss() -> Callable[[], int]:
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak_working_set",
                "working_set",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    process = kernel.GetCurrentProcess()

    def read() -> int:
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if not query(process, ctypes.byref(counters), counters.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.working_set)

    return read


def rss_reader() -> Callable[[], int]:
    if os.name == "nt":
        return windows_rss()
    if Path("/proc/self/statm").exists():
        page_size = os.sysconf("SC_PAGE_SIZE")
        return lambda: int(Path("/proc/self/statm").read_text().split()[1]) * page_size
    import resource

    # macOS reports ru_maxrss in bytes. This fallback is process high-water RSS.
    return lambda: int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class FlanJudge:
    def __init__(self, path: str) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path)

    def complete(self, prompt: str) -> str:
        import torch

        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            generated = self.model.generate(**encoded, max_new_tokens=12, do_sample=False)
        label = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        return label.upper().replace(" ", "_")


def evaluate(
    examples: list[Example],
    model: str,
    config: ClaimVerificationConfig | None,
    judge: FlanJudge | None = None,
) -> dict:
    read_rss = rss_reader()
    start_rss = read_rss()
    peak_rss = [start_rss]
    done = threading.Event()

    def monitor() -> None:
        while not done.wait(0.025):
            peak_rss[0] = max(peak_rss[0], read_rss())

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    rows = []
    try:
        for idx, example in enumerate(examples, 1):
            start = time.perf_counter()
            result = verify(
                example.question,
                example.answer,
                list(example.context),
                nli_model=model,
                claim_config=config,
                llm_client=judge,
                use_llm_judge=judge is not None,
            )
            elapsed = (time.perf_counter() - start) * 1000
            meta = result.metadata
            pairs = meta.get("nli_pairs")
            if pairs is None:
                units, _, _ = _build_context_units(list(example.context))
                pairs = len(units) * len(split_sentences(example.answer))
            rows.append(
                {
                    "id": example.id,
                    "pair_id": example.pair_id,
                    "gold": example.hallucinated,
                    "flagged": not result.verification_passed,
                    "latency_ms": elapsed,
                    "nli_pairs": pairs,
                    "bundles": meta.get("evidence_bundles", 0),
                    "second_stage_pairs": meta.get("second_stage_pairs", 0),
                    "judge_calls": meta.get("judge_calls", 0),
                }
            )
            if idx % 12 == 0:
                print(f"  {idx}/{len(examples)}", flush=True)
    finally:
        done.set()
        watcher.join()
    elapsed = [row["latency_ms"] for row in rows]
    return {
        "metrics": metrics(rows),
        "predictions": rows,
        "latency_p50_ms": statistics.median(elapsed),
        "latency_p95_ms": statistics.quantiles(elapsed, n=20, method="inclusive")[18],
        "rss_start_mib": start_rss / 2**20,
        "rss_peak_mib": max(peak_rss[0], read_rss()) / 2**20,
        "nli_pairs_mean": statistics.mean(row["nli_pairs"] for row in rows),
        "bundles_total": sum(row["bundles"] for row in rows),
        "second_stage_pairs_total": sum(row["second_stage_pairs"] for row in rows),
        "judge_calls_total": sum(row["judge_calls"] for row in rows),
    }


def gold_retrieval(path: Path, embedding_path: str) -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))
    results = {}
    for method in ("bm25", "dense", "hybrid"):
        config = EvidenceRetrievalConfig(
            method=method,
            embedding_model=embedding_path,
            top_k=2,
            contradiction_k=1,
        )
        rows = []
        for case in cases:
            passages = source_passages(case["chunks"], config.max_passage_chars)
            (choice,) = retrieve(passages, [case["claim"]], case["question"], config)
            selected = {span.chunk_idx for idx in choice.indices for span in passages[idx].spans}
            gold = set(case["gold_chunks"])
            rows.append(
                {
                    "id": case["id"],
                    "selected_chunks": sorted(selected),
                    "gold_chunks": sorted(gold),
                    "hits": len(gold & selected),
                }
            )
        results[method] = {
            "recall": sum(row["hits"] for row in rows)
            / sum(len(row["gold_chunks"]) for row in rows),
            "all_gold_retrieved": sum(row["hits"] == len(row["gold_chunks"]) for row in rows)
            / len(rows),
            "rows": rows,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["halueval", "ragtruth"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-sources", type=int)
    parser.add_argument("--validation-sources", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deberta", action="store_true")
    parser.add_argument("--escalations", action="store_true")
    parser.add_argument("--escalation-sources", type=int, default=24)
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if any(
        value is not None and value < 1
        for value in (
            args.development_sources,
            args.validation_sources,
            args.escalation_sources,
            args.threads,
        )
    ):
        parser.error("source counts and threads must be positive")
    if args.validation_only and args.escalations:
        parser.error("escalation ablations are restricted to development")

    import torch
    from huggingface_hub import snapshot_download

    def model_path(model: tuple[str, str]) -> str:
        return snapshot_download(
            model[0],
            revision=model[1],
            local_files_only=args.offline,
            ignore_patterns=["*.bin", "onnx/*", "openvino/*"],
        )

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    halueval = args.dataset == "halueval"
    primary = (DEFAULT_MODEL, DEFAULT_REVISION) if args.deberta else LIGHT_NLI
    model = model_path(primary)
    get_nli_model(model)
    dense = model_path(DENSE_MODEL)
    full = EvidenceRetrievalConfig(embedding_model=dense)
    loader = load_halueval if halueval else load_ragtruth
    splits, _ = split_examples(loader(args.data_dir), args.seed)
    development = sample(
        splits["development"], args.development_sources or (100 if halueval else 16), args.seed
    )
    validation = sample(
        splits["validation"], args.validation_sources or (60 if halueval else 8), args.seed
    )
    profiles = {
        "legacy": None,
        "phase3": ClaimVerificationConfig(),
        "hybrid": ClaimVerificationConfig(retrieval=full),
        "bm25": ClaimVerificationConfig(retrieval=full.model_copy(update={"method": "bm25"})),
        "dense": ClaimVerificationConfig(retrieval=full.model_copy(update={"method": "dense"})),
        "single_only": ClaimVerificationConfig(
            retrieval=full.model_copy(update={"max_bundles": 0})
        ),
        "no_counter_query": ClaimVerificationConfig(
            retrieval=full.model_copy(update={"contradiction_k": 0})
        ),
    }
    chosen = args.profiles or (list(profiles) if halueval else ["phase3", "hybrid"])
    if set(chosen) - profiles.keys():
        parser.error(f"invalid profile; choose from {', '.join(profiles)}")
    if args.validation_only and not {"phase3", "hybrid"}.intersection(chosen):
        parser.error("select phase3 or hybrid for validation")
    report: dict[str, Any] = {
        "protocol": {
            "dataset": args.dataset,
            "dataset_files": {
                path.name: hash_file(path) for path in dataset_files(args.data_dir, args.dataset)
            },
            "dataset_revision": git_value(args.data_dir, "rev-parse", "HEAD"),
            "primary_model": primary,
            "embedding_model": DENSE_MODEL,
            "threads": args.threads,
            "seed": args.seed,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "test_scored": False,
            "development_sources": len({row.source_id for row in development}),
            "validation_sources": len({row.source_id for row in validation}),
            "code_files": {
                str(path): hash_file(path) for path in sorted(Path("athena_verify").rglob("*.py"))
            },
        },
        "development": {},
        "validation": {},
        "escalations": {},
        "complete": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)

    raw_cache = {}

    def comparison(rows: list[Example], profile: str) -> dict:
        use_cache = profile not in {"legacy", "phase3", "hybrid"}

        def predict(pairs, *, model_name, batch_size=32):
            missing = [
                (premise, claim)
                for premise, claim in pairs
                if not use_cache or (model_name, premise, claim) not in raw_cache
            ]
            if missing:
                scores = batch_compute_nli(missing, model_name=model_name, batch_size=batch_size)
                raw_cache.update(
                    ((model_name, *pair), score)
                    for pair, score in zip(missing, scores, strict=True)
                )
            return [raw_cache[(model_name, premise, claim)] for premise, claim in pairs]

        with (
            patch("athena_verify.atomic.batch_compute_nli", side_effect=predict),
            patch("athena_verify.hybrid.batch_compute_nli", side_effect=predict),
        ):
            result = evaluate(rows, model, profiles[profile])
        if use_cache:
            for key in ("latency_p50_ms", "latency_p95_ms", "rss_start_mib", "rss_peak_mib"):
                result.pop(key)
        return result

    if not args.validation_only:
        for name in chosen:
            print(f"Development {name}", flush=True)
            report["development"][name] = comparison(development, name)
            save()
    raw_cache.clear()
    for name in ("phase3", "hybrid"):
        if name in chosen:
            print(f"Validation {name}", flush=True)
            report["validation"][name] = comparison(validation, name)
            save()
    if halueval:
        report["retrieval_gold"] = gold_retrieval(Path("benchmarks/evidence_gold.json"), dense)
        save()
    if args.escalations:
        probe = sample(splits["development"], args.escalation_sources, args.seed)
        second = LIGHT_NLI if args.deberta else (DEFAULT_MODEL, DEFAULT_REVISION)
        for name in ("hybrid", "second_stage", "local_llm_judge"):
            print(f"Development escalation {name}", flush=True)
            config, judge = full, None
            if name == "second_stage":
                config = full.model_copy(update={"second_stage_model": model_path(second)})
            if name == "local_llm_judge":
                judge = FlanJudge(model_path(JUDGE_MODEL))
            report["escalations"][name] = evaluate(
                probe, model, ClaimVerificationConfig(retrieval=config), judge
            )
            save()
        report["protocol"]["judge_model"] = JUDGE_MODEL
        report["protocol"]["second_stage_model"] = second
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
