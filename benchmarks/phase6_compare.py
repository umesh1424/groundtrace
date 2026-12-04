"""Matched Phase 6 development and validation comparison, with no test scoring."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import median

import numpy as np

from athena_verify.models import ClaimVerificationConfig
from athena_verify.nli import get_nli_model
from benchmarks.baseline import hash_file, metrics
from benchmarks.phase4_evidence import rss_reader, sample
from benchmarks.phase5_collect import (
    DATASETS,
    NLI_MODELS,
    RESULTS,
    SEED,
    code_hashes,
    environment,
    feature,
    get_model_paths,
    load,
    row_key,
    save,
)
from benchmarks.phase5_select import confidence, read


def profiles(dense: str) -> dict[str, ClaimVerificationConfig | None]:
    raw = read(RESULTS / "phase5-lock.json")["selection"]["config"]
    raw["retrieval"]["embedding_model"] = dense
    risk = ClaimVerificationConfig.model_validate(raw)
    retrieval = risk.retrieval
    assert retrieval is not None
    return {
        "legacy": None,
        "phase3": ClaimVerificationConfig(),
        "phase4": ClaimVerificationConfig(retrieval=retrieval),
        "phase5": risk,
        "phase6": risk.model_copy(
            update={"retrieval": retrieval.model_copy(update={"require_evidence_binding": True})}
        ),
    }


def run(
    dataset: str,
    output: Path,
    dev_groups: int,
    val_groups: int,
    *,
    alternate: Path | None = None,
    second_stage: bool = False,
    binding_only: bool = False,
) -> None:
    splits, files = load(dataset)
    model, dense = get_model_paths(dataset, offline=True)
    arms = profiles(dense)
    models = dict.fromkeys(arms, model)
    if alternate is not None:
        if not alternate.is_dir() or not list(alternate.glob("*.safetensors")):
            raise ValueError("alternate model must be a local safetensors checkpoint")
        get_nli_model(str(alternate.resolve())).model.float()
        phase6 = arms["phase6"]
        assert phase6 is not None and phase6.retrieval is not None
        if second_stage:
            phase6 = phase6.model_copy(
                update={
                    "retrieval": phase6.retrieval.model_copy(
                        update={"second_stage_model": str(alternate.resolve())}
                    )
                }
            )
        arms = {"phase6_alternate": phase6}
        models = {"phase6_alternate": model if second_stage else str(alternate.resolve())}
    if binding_only:
        arms = {"phase6": arms["phase6"]}
    read_rss = rss_reader()
    report = {
        "complete": False,
        "dataset": dataset,
        "dataset_files": files,
        "environment": environment(),
        "seed": SEED,
        "model": NLI_MODELS[dataset],
        "code_hashes": {**code_hashes(), __file__: hash_file(Path(__file__))},
        "alternate_checkpoint": (
            {p.name: hash_file(p) for p in alternate.iterdir() if p.is_file()}
            if alternate
            else None
        ),
        "second_stage": second_stage,
        "alternate_dtype": "float32" if alternate else None,
        "profiles": {
            name: config.model_dump() if config else None for name, config in arms.items()
        },
        "splits": {},
    }
    for split, size in (("development", dev_groups), ("validation", val_groups)):
        cohort = sample(splits[split], size, SEED)
        if len({row.hallucinated for row in cohort}) != 2:
            raise ValueError(f"{split} needs both classes")
        results = report["splits"][split] = {"arms": {}}
        for name, config in arms.items():
            rows, times = [], []
            peak = read_rss()
            feature(cohort[0], models[name], config)
            for row in cohort:
                start = time.perf_counter()
                value = feature(row, models[name], config)
                times.append(time.perf_counter() - start)
                peak = max(peak, read_rss())
                rows.append({**row_key(row), **value, "answer_words": len(row.answer.split())})
            results["arms"][name] = {
                "predictions": rows,
                "metrics": metrics(rows),
                "length_strata": {
                    label: metrics([{**row, "pair_id": ""} for row in chunk])
                    for label, chunk in (
                        ("under_30_words", [r for r in rows if r["answer_words"] < 30]),
                        ("at_least_30_words", [r for r in rows if r["answer_words"] >= 30]),
                    )
                    if len({r["gold"] for r in chunk}) == 2
                },
                "latency_p50_s": median(times),
                "latency_p95_s": float(np.percentile(times, 95)),
                "max_rss_sample_bytes": peak,
            }
            save(output, report)
            print(dataset, split, name, metrics(rows), flush=True)
        results["paired_95_percent_intervals"] = {
            reference: confidence(
                {
                    "locked_candidate": results["arms"]["phase6"],
                    "legacy_reference": results["arms"][reference],
                }
            )
            for reference in arms
            if "phase6" in arms and reference != "phase6"
        }
    report["complete"] = True
    save(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev-groups", type=int, required=True)
    parser.add_argument("--val-groups", type=int, required=True)
    parser.add_argument("--alternate-model", type=Path)
    parser.add_argument("--second-stage", action="store_true")
    parser.add_argument("--binding-only", action="store_true")
    args = parser.parse_args()
    if min(args.dev_groups, args.val_groups) < 1:
        parser.error("cohort sizes must be positive")
    if args.second_stage and args.alternate_model is None:
        parser.error("--second-stage requires --alternate-model")
    if args.binding_only and args.alternate_model:
        parser.error("--binding-only and --alternate-model are mutually exclusive")
    run(
        args.dataset,
        args.output,
        args.dev_groups,
        args.val_groups,
        alternate=args.alternate_model,
        second_stage=args.second_stage,
        binding_only=args.binding_only,
    )
