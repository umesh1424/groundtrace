"""Build a matched validation gate and paired intervals from Phase 6 reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from athena_verify.models import ClaimScore
from athena_verify.risk import AnswerRiskConfig, score_claims
from benchmarks.baseline import metrics
from benchmarks.phase5_collect import DATASETS, save
from benchmarks.phase5_select import confidence, read


def membership(predictions: list[dict]) -> list[tuple]:
    return [(r["id"], r["source_id"], r["pair_id"], r["gold"]) for r in predictions]


def cached_reference(cache: dict, candidate: dict, risk: AnswerRiskConfig) -> dict:
    """Reuse Phase 5 FP32 decisions on matching development and validation rows."""
    if not cache["complete"] or cache["test_scored"]:
        raise ValueError("reference cache must be complete and exclude test results")
    for key in ("dataset", "dataset_files", "seed"):
        if cache[key] != candidate[key]:
            raise ValueError(f"mismatched cached {key}")
    if cache["nli"] != candidate["model"]:
        raise ValueError("mismatched cached NLI revision")
    reference = {**candidate, "splits": {}}
    for split in ("development", "validation"):
        source = {row["id"]: row for row in cache[split]}
        rows = candidate["splits"][split]["arms"]["phase6"]["predictions"]
        matched = [source[row["id"]] for row in rows]
        if membership(matched) != membership(rows):
            raise ValueError(f"cached {split} membership differs")
        arms = {}
        for name, key in {
            "legacy": "legacy",
            "phase3": "atomic/0.72/0.90",
            "phase4": "hybrid/0.72/0.90",
            "phase5": "hybrid/0.72/0.80",
        }.items():
            predictions = []
            for row in matched:
                value = row["profiles"][key]
                flagged = value["flagged"]
                if name == "phase5":
                    claims = [
                        ClaimScore(text="", proposition="", **claim) for claim in value["claims"]
                    ]
                    flagged = score_claims(claims, risk, empty_answer=value["empty"]).flagged
                predictions.append({**row, "flagged": flagged})
            arms[name] = {"predictions": predictions, "metrics": metrics(predictions)}
        reference["splits"][split] = {"arms": arms}
    return reference


def assess(reference: dict, candidate: dict) -> dict:
    if not reference["complete"] or not candidate["complete"]:
        raise ValueError("incomplete benchmark")
    for key in ("dataset", "dataset_files", "seed", "model"):
        if reference[key] != candidate[key]:
            raise ValueError(f"mismatched {key}")
    results = {}
    for split in ("development", "validation"):
        arms = {
            **reference["splits"][split]["arms"],
            **candidate["splits"][split]["arms"],
        }
        selected = arms["phase6"]
        for name, arm in arms.items():
            if membership(arm["predictions"]) != membership(selected["predictions"]):
                raise ValueError(f"unmatched {split} rows for {name}")
        results[split] = {
            "metrics": {name: arm["metrics"] for name, arm in arms.items()},
            "paired_95_percent_intervals": {
                name: confidence({"locked_candidate": selected, "legacy_reference": arm})
                for name, arm in arms.items()
                if name != "phase6"
            },
        }
    values = results["validation"]["metrics"]
    current, old = values["phase6"], values["phase5"]
    release = {
        metric: current[metric] is not None and current[metric] >= 0.85
        for metric in ("accuracy", "precision", "recall", "f1")
    }
    release["false_positive_rate"] = current["false_positive_rate"] <= 0.15
    return {
        "dataset": reference["dataset"],
        "results": results,
        "validation_checks": {
            "recall_floor": release["recall"],
            "no_f1_regression": current["f1"] >= old["f1"],
            "fpr_increase_at_most_two_points": current["false_positive_rate"]
            <= old["false_positive_rate"] + 0.02,
            "targets": release,
            "passes_release_gate": all(release.values())
            and current["f1"] >= old["f1"]
            and current["false_positive_rate"] <= old["false_positive_rate"] + 0.02,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {}
    risk = AnswerRiskConfig.model_validate(
        read(args.reports / "phase5-lock.json")["selection"]["config"]["answer_risk"]
    )
    for dataset in DATASETS:
        candidate = read(args.reports / f"phase6-{dataset}-binding.json")
        fresh = args.reports / f"phase6-{dataset}-pilot.json"
        if fresh.exists() and (reference := read(fresh))["complete"]:
            provenance = "fresh Phase 6 inference"
        else:
            cache = read(args.reports / f"phase5-{dataset}-features.json")
            reference = cached_reference(cache, candidate, risk)
            provenance = "matched Phase 5 FP32 development and validation cache"
        results[dataset] = {**assess(reference, candidate), "reference_provenance": provenance}
    save(args.output, results)
