"""Fit on development data, select on validation, and lock the test protocol."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from athena_verify import AnswerRiskConfig, ClaimScore, ScoreCalibration
from athena_verify.risk import score_claims
from benchmarks.baseline import hash_file, metrics
from benchmarks.phase5_collect import (
    DATASETS,
    DENSE_MODEL,
    HISTORICAL,
    NLI_MODELS,
    RAGTRUTH_SMOKE,
    RESULTS,
    SEED,
    checkpoint_hashes,
    code_hashes,
    environment,
    get_model_paths,
    load,
    model_manifest,
    reference_profiles,
    save,
    test_examples,
)

REFERENCE_PROFILES = {
    "legacy": "legacy",
    "atomic": "atomic/0.72/0.90",
    "dense": "dense/0.72/0.90",
    "hybrid": "hybrid/0.72/0.90",
}
TEST_RAGTRUTH_SOURCES = 20
BOOTSTRAPS = 2500
RISK_WEIGHTS = tuple(product((0.40, 0.65, 0.85), (0.50, 0.85)))
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "false_positive_rate")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([row["gold"] for row in rows], dtype=bool)


def calibrators(raw: np.ndarray, gold: np.ndarray) -> list[ScoreCalibration]:
    result = [ScoreCalibration()]
    positive = int(gold.sum())
    negative = len(gold) - positive
    if min(positive, negative) < 10 or len(np.unique(raw)) < 2:
        return result
    platt = LogisticRegression(C=10).fit(raw.reshape(-1, 1), gold)
    slope = float(platt.coef_[0, 0])
    intercept = float(platt.intercept_[0])
    if slope < 0:
        slope = 0.0
        intercept = math.log(positive / negative)
    result.append(ScoreCalibration(method="platt", slope=slope, intercept=intercept))
    if len(gold) >= 100 and min(positive, negative) >= 25 and len(np.unique(raw)) >= 8:
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw, gold)
        result.append(
            ScoreCalibration(
                method="isotonic", x=tuple(iso.X_thresholds_), y=tuple(iso.y_thresholds_)
            )
        )
    return result


def probabilities(raw: np.ndarray, calibration: ScoreCalibration) -> np.ndarray:
    return np.array([calibration.probability(float(score)) for score in raw])


def calibration_report(gold: np.ndarray, probability: np.ndarray) -> dict:
    ece = 0.0
    bins = np.minimum((10 * probability).astype(int), 9)
    for idx in range(10):
        members = bins == idx
        if members.any():
            ece += float(members.mean()) * abs(
                float(gold[members].mean()) - float(probability[members].mean())
            )
    return {
        "auroc": float(roc_auc_score(gold, probability)),
        "auprc": float(average_precision_score(gold, probability)),
        "brier": float(np.mean((probability - gold) ** 2)),
        "ece": ece,
    }


def curves(gold: np.ndarray, probability: np.ndarray) -> dict:
    p, r, _ = precision_recall_curve(gold, probability)
    fpr, tpr, _ = roc_curve(gold, probability)
    return {
        "precision_recall": {"recall": r.tolist(), "precision": p.tolist()},
        "roc": {"false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist()},
    }


def selective_report(gold: np.ndarray, flagged: np.ndarray, abstain: np.ndarray) -> dict:
    retained = ~abstain
    return {
        "coverage": float(retained.mean()),
        "selective_accuracy": float((gold[retained] == flagged[retained]).mean())
        if retained.any()
        else None,
        "abstained": int(abstain.sum()),
        "abstained_hallucinated": int(gold[abstain].sum()),
    }


def binary(gold: np.ndarray, flag: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(gold & flag))
    fp = int(np.sum(~gold & flag))
    fn = int(gold.sum()) - tp
    tn = len(gold) - tp - fp - fn
    return {
        "accuracy": (tp + tn) / len(gold),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "false_positive_rate": fp / (fp + tn),
    }


def decisions(rows: list[dict], flag: np.ndarray) -> dict:
    return metrics([{**row, "flagged": bool(f)} for row, f in zip(rows, flag, strict=True)])


def original(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    features = [row["profiles"][key] for row in rows]
    return (
        np.array([1 - item["trust"] for item in features]),
        np.array([item["flagged"] for item in features], dtype=bool),
    )


def risk_input(rows: list[dict], key: str) -> list[tuple[list[ClaimScore], bool]]:
    answer = []
    for row in rows:
        item = row["profiles"][key]
        claims = [ClaimScore(text="", proposition="", **value) for value in item["claims"]]
        answer.append((claims, item["empty"]))
    return answer


def raw_risk(items: list[tuple[list[ClaimScore], bool]], config: AnswerRiskConfig) -> np.ndarray:
    return np.array(
        [score_claims(claims, config, empty_answer=empty).raw_score for claims, empty in items]
    )


def decision_masks(items: list[tuple[list[ClaimScore], bool]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([empty for _, empty in items], dtype=bool),
        np.array([any(c.status != "NON_FACTUAL" for c in claims) for claims, _ in items]),
    )


def flags_at(
    probability: np.ndarray, threshold: float, masks: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    empty, factual = masks
    return ((probability >= threshold) & factual) | empty


@dataclass(frozen=True)
class Point:
    key: str
    weight: float
    mean: float
    calibration: ScoreCalibration
    threshold: float
    scores: dict
    brier: float
    qualifies: bool
    recall_floor: bool


def rank(point: Point, baselines: dict) -> tuple:
    readings = list(point.scores.values())
    min_balanced = min((m["recall"] + 1 - m["false_positive_rate"]) / 2 for m in readings)
    worst_fpr_gain = min(
        baselines[d]["false_positive_rate"] - m["false_positive_rate"]
        for d, m in point.scores.items()
    )
    return (
        point.qualifies,
        point.recall_floor,
        worst_fpr_gain if point.qualifies else min_balanced,
        statistics_mean([m["f1"] for m in readings]),
        -point.brier,
    )


def statistics_mean(values: list[float]) -> float:
    return sum(values) / len(values)


def review(frame: dict, configuration: dict, output: Path) -> None:
    grouped = {}
    policy = AnswerRiskConfig.model_validate(configuration["config"]["answer_risk"])
    profile = configuration["profile"]
    for dataset, report in frame.items():
        rows = report["development"]
        sources, _ = load(dataset)
        development = {r.id: r for r in sources["development"]}
        variants = risk_input(rows, profile)
        flag = flags_at(
            probabilities(raw_risk(variants, policy), policy.calibration),
            policy.decision_threshold,
            decision_masks(variants),
        )
        labels_by_error: dict[str, list[dict]] = defaultdict(list)
        categories: dict[str, Counter] = defaultdict(Counter)
        for row, (claims, _), flagged in zip(rows, variants, flag, strict=True):
            if flagged == row["gold"]:
                continue
            kind = "false_negative" if row["gold"] else "false_positive"
            kinds = [
                "CONFLICTING" if c.conflict else c.status
                for c in claims
                if c.status != "NON_FACTUAL"
            ]
            category = next(
                (c for c in ("CONFLICTING", "CONTRADICTED", "INSUFFICIENT_EVIDENCE") if c in kinds),
                "SUPPORTED_ONLY" if kinds else "NO_FACTUAL_CLAIMS",
            )
            categories[kind][category] += 1
            source = development[row["id"]]
            labels_by_error[kind].append(
                {
                    "id": row["id"],
                    "question": source.question,
                    "answer": source.answer,
                    "evidence": list(source.context),
                    "category": category,
                    "claims": row["profiles"][profile]["claims"],
                }
            )
        # Sample from each error category so the audit includes competing causes.
        sample_errors = {}
        for kind, error_rows in labels_by_error.items():
            seen = Counter()
            sample_errors[kind] = []
            for row in sorted(error_rows, key=lambda item: item["id"]):
                if seen[row["category"]] < 2:
                    seen[row["category"]] += 1
                    sample_errors[kind].append(row)
        grouped[dataset] = {"counts": categories, "examples": sample_errors}
    save(output, grouped)


def select(lock_path: Path, output: Path) -> None:
    if lock_path.exists():
        raise FileExistsError(f"selection already locked: {lock_path}")
    paths = {d: RESULTS / f"phase5-{d}-features.json" for d in DATASETS}
    frame = {d: read(path) for d, path in paths.items()}
    if any(
        not r["complete"]
        or r["test_scored"]
        or r["environment"] != environment()
        or r["dataset"] != d
        or r["seed"] != SEED
        or r["nli"] != list(NLI_MODELS[d])
        or r.get("nli_cache") != "fp32_model_and_text_pair"
        or r["nli_backend"] != "fp32"
        or r["dense"] != list(DENSE_MODEL)
        for d, r in frame.items()
    ):
        raise ValueError("require complete matching development and validation feature runs")
    dev = {d: r["development"] for d, r in frame.items()}
    val = {d: r["validation"] for d, r in frame.items()}
    dev_gold = np.concatenate([labels(dev[d]) for d in DATASETS])
    val_gold = {d: labels(val[d]) for d in DATASETS}
    references: dict = {}
    reference_calibrations = {}
    val_curves = {d: {} for d in DATASETS}
    for mode, key in REFERENCE_PROFILES.items():
        dev_values = {d: original(dev[d], key) for d in DATASETS}
        val_values = {d: original(val[d], key) for d in DATASETS}
        candidates = calibrators(np.concatenate([dev_values[d][0] for d in DATASETS]), dev_gold)
        cal = min(
            candidates,
            key=lambda c: statistics_mean(
                [
                    calibration_report(val_gold[d], probabilities(val_values[d][0], c))["brier"]
                    for d in DATASETS
                ]
            ),
        )
        reference_calibrations[mode] = cal
        references[mode] = {
            "calibrator": cal.model_dump(),
            "development": {d: decisions(dev[d], dev_values[d][1]) for d in DATASETS},
            "validation": {},
        }
        for d in DATASETS:
            probability = probabilities(val_values[d][0], cal)
            references[mode]["validation"][d] = {
                "binary": decisions(val[d], val_values[d][1]),
                **calibration_report(val_gold[d], probability),
            }
            val_curves[d][mode] = curves(val_gold[d], probability)

    baselines = {d: references["legacy"]["validation"][d]["binary"] for d in DATASETS}
    profile_registry = reference_profiles(DENSE_MODEL[0])
    best: Point | None = None
    totals = Counter()
    by_engine: dict[str, Point] = {}
    for key in profile_registry:
        if key == "legacy":
            continue
        dev_input = {d: risk_input(dev[d], key) for d in DATASETS}
        val_input = {d: risk_input(val[d], key) for d in DATASETS}
        masks = {d: decision_masks(val_input[d]) for d in DATASETS}
        for insufficient, mean in RISK_WEIGHTS:
            risk = AnswerRiskConfig(insufficient_weight=insufficient, mean_weight=mean)
            training = np.concatenate([raw_risk(dev_input[d], risk) for d in DATASETS])
            validation = {d: raw_risk(val_input[d], risk) for d in DATASETS}
            for cal in calibrators(training, dev_gold):
                values = {d: probabilities(validation[d], cal) for d in DATASETS}
                joint = np.concatenate(list(values.values()))
                # Use observed validation scores and a few common thresholds.
                ordered = np.unique(joint)
                midpoints = (ordered[:-1] + ordered[1:]) / 2
                grid = np.quantile(midpoints, np.linspace(0, 1, 25)) if len(midpoints) else []
                thresholds = np.unique(
                    np.clip(
                        np.concatenate(
                            (
                                grid,
                                [0.25, 0.40, 0.50, 0.60, 0.75],
                            )
                        ),
                        1e-9,
                        1.0,
                    )
                )
                mean_brier = statistics_mean(
                    [float(np.mean((values[d] - val_gold[d]) ** 2)) for d in DATASETS]
                )
                for threshold in thresholds:
                    flags = {d: flags_at(values[d], threshold, masks[d]) for d in DATASETS}
                    if any(flag.all() or not flag.any() for flag in flags.values()):
                        continue
                    readings = {d: binary(val_gold[d], flags[d]) for d in DATASETS}
                    recall_floor = all(m["recall"] >= 0.80 for m in readings.values())
                    qualifies = all(
                        m["recall"] >= 0.85
                        and m["false_positive_rate"] <= baselines[d]["false_positive_rate"] - 0.05
                        and m["f1"] >= baselines[d]["f1"]
                        for d, m in readings.items()
                    )
                    point = Point(
                        key,
                        insufficient,
                        mean,
                        cal,
                        float(threshold),
                        readings,
                        mean_brier,
                        qualifies,
                        recall_floor,
                    )
                    totals["nontrivial_operating_points"] += 1
                    totals["qualifying_points"] += int(qualifies)
                    engine = key.split("/")[0]
                    if engine not in by_engine or rank(point, baselines) > rank(
                        by_engine[engine], baselines
                    ):
                        by_engine[engine] = point
                    if best is None or rank(point, baselines) > rank(best, baselines):
                        best = point
    if best is None:
        raise ValueError("validation produced no nontrivial research candidate")

    def summarize(point: Point) -> dict:
        return {
            "profile": point.key,
            "calibration": point.calibration.method,
            "answer_threshold": point.threshold,
            "insufficient_weight": point.weight,
            "mean_weight": point.mean,
            "qualifies": point.qualifies,
            "validation": point.scores,
        }

    risk = AnswerRiskConfig(
        insufficient_weight=best.weight,
        mean_weight=best.mean,
        calibration=best.calibration,
        decision_threshold=best.threshold,
        abstain_margin=0.10,
    )
    engine = profile_registry[best.key]
    assert engine is not None
    configuration = {
        "profile": best.key,
        "status": "qualifying_research" if best.qualifies else "research_only",
        "meets_recall_floor": best.recall_floor,
        "config": engine.model_copy(update={"answer_risk": risk}).model_dump(exclude_none=True),
        "legacy_calibration": reference_calibrations["legacy"].model_dump(),
        "default_promoted": False,
    }
    calibration_comparison = {}
    threshold_comparison = {}
    candidate_scored = {"development": {}, "validation": {}}
    train_risk = np.concatenate([raw_risk(risk_input(dev[d], best.key), risk) for d in DATASETS])
    for d in DATASETS:
        for split, cohorts in (("development", dev), ("validation", val)):
            rows = cohorts[d]
            items = risk_input(rows, best.key)
            raw = raw_risk(items, risk)
            probability = probabilities(raw, best.calibration)
            empty, factual = decision_masks(items)
            gold = labels(rows)
            flags = flags_at(probability, best.threshold, (empty, factual))
            candidate_scored[split][d] = {
                "binary": decisions(rows, flags),
                **calibration_report(gold, probability),
                "selective": selective_report(
                    gold, flags, empty | (factual & (np.abs(probability - best.threshold) <= 0.10))
                ),
            }
            if split == "validation":
                val_curves[d]["locked_candidate"] = curves(gold, probability)
                calibration_comparison[d] = {
                    c.method: calibration_report(gold, probabilities(raw, c))
                    for c in calibrators(train_risk, dev_gold)
                }
                threshold_comparison[d] = [
                    {
                        "threshold": threshold,
                        **decisions(rows, flags_at(probability, threshold, (empty, factual))),
                    }
                    for threshold in sorted({0.25, 0.40, 0.50, 0.60, 0.75, best.threshold})
                ]
                candidate_scored[split][d]["abstention_sweep"] = [
                    {
                        "margin": margin,
                        **selective_report(
                            gold,
                            flags,
                            empty
                            if margin == 0
                            else (
                                empty | (factual & (np.abs(probability - best.threshold) <= margin))
                            ),
                        ),
                    }
                    for margin in (0.0, 0.05, 0.10, 0.20)
                ]
    results = {
        "selection": configuration,
        "candidate": candidate_scored,
        "original_modes": references,
        "calibration_comparison": calibration_comparison,
        "threshold_comparison": threshold_comparison,
        "validation_curves": val_curves,
        "best_by_engine": {name: summarize(point) for name, point in by_engine.items()},
        "search_counts": totals,
        "selection_gate": (
            "Each validation split requires recall >= .85, FPR gain >= .05, and legacy F1 retained"
        ),
    }

    # Construct test membership only after validation selection is complete.
    cohorts = {}
    for d in DATASETS:
        splits, files = load(d)
        if files != frame[d]["dataset_files"]:
            raise ValueError("dataset changed between scoring and lock")
        sets = {}
        for name, rows in (("development", dev[d]), ("validation", val[d])):
            ids = [r["id"] for r in rows]
            gold_by_id = {e.id: e.hallucinated for e in splits[name]}
            if len(set(ids)) != len(ids) or any(
                gold_by_id.get(row["id"]) != row["gold"] for row in rows
            ):
                raise ValueError(f"invalid {name} membership")
            sets[name + "_ids"] = ids
        test = test_examples(d, splits, TEST_RAGTRUTH_SOURCES)
        if {x.id for x in test} & set(sets["development_ids"] + sets["validation_ids"]):
            raise ValueError("calibration and test membership overlap")
        cohorts[d] = {**sets, "test_ids": [row.id for row in test], "dataset_files": files}
    lock = {
        "selection": configuration,
        "models": model_manifest(),
        "code_sha256": code_hashes(),
        "environment": environment(),
        "checkpoint_files": {
            d: checkpoint_hashes(*get_model_paths(d, offline=True)) for d in DATASETS
        },
        "feature_sha256": {d: hash_file(path) for d, path in paths.items()},
        "historical_membership_source_sha256": hash_file(HISTORICAL),
        "ragtruth_smoke_membership_source_sha256": hash_file(RAGTRUTH_SMOKE),
        "cohorts": cohorts,
        "ragtruth_test_sources": TEST_RAGTRUTH_SOURCES,
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAPS,
        "test_arms": ["locked_candidate", "legacy_reference"],
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("x", encoding="utf-8") as file:
        json.dump(lock, file, indent=2, allow_nan=False)
        file.write("\n")
    fingerprint = lock_path.with_name(f"{lock_path.stem}.sha256.json")
    with fingerprint.open("x", encoding="utf-8") as file:
        json.dump({"sha256": hash_file(lock_path)}, file)
    save(output, results)
    review(frame, configuration, RESULTS / "phase5-development-audit.json")
    print(
        json.dumps(
            {"selection": configuration, "validation": candidate_scored["validation"]}, indent=2
        ),
        flush=True,
    )


def confidence(profiles: dict) -> dict:
    arms = [profiles[name]["predictions"] for name in ("locked_candidate", "legacy_reference")]
    if [row["id"] for row in arms[0]] != [row["id"] for row in arms[1]]:
        raise ValueError("paired bootstrap requires identical answer order")
    blocks: dict[str, list[int]] = defaultdict(list)
    for idx, (left, right) in enumerate(zip(*arms, strict=True)):
        if left["gold"] != right["gold"]:
            raise ValueError("inconsistent gold label in paired profiles")
        blocks[left["source_id"]].append(idx)
    counts = np.zeros((2, len(blocks), 4))
    for a, rows in enumerate(arms):
        for g, indices in enumerate(blocks.values()):
            for idx in indices:
                row = rows[idx]
                counts[a, g, 2 * int(not row["flagged"]) + int(not row["gold"])] += 1
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, len(blocks), size=(BOOTSTRAPS, len(blocks)))
    totals = counts[:, sampled, :].sum(axis=2)
    tp, fp, fn, tn = np.moveaxis(totals, -1, 0)

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)

    results = {
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }
    if all(row.get("pair_id") for row in arms[0]):
        correct = np.array(
            [
                [
                    all(rows[i]["flagged"] == rows[i]["gold"] for i in indices)
                    for indices in blocks.values()
                ]
                for rows in arms
            ]
        )
        results["pair_accuracy"] = correct[:, sampled].mean(axis=2)
    return {
        name: {
            key: (
                np.nanpercentile(values, [2.5, 97.5]).tolist()
                if np.isfinite(values).any()
                else None
            )
            for key, values in zip(
                ("candidate", "legacy", "candidate_minus_legacy"),
                (*pair, pair[0] - pair[1]),
                strict=True,
            )
        }
        for name, pair in results.items()
    }


def report_test(profiles: dict, dataset: str) -> dict:
    results = {}
    for name, profile in profiles.items():
        rows = profile["predictions"]
        gold = labels(rows)
        probability = np.array([r["probability"] for r in rows])
        flags = np.array([r["flagged"] for r in rows])
        abstain = np.array([r["abstain"] for r in rows])
        results[name] = {
            "binary": metrics(rows),
            **calibration_report(gold, probability),
            "selective": selective_report(gold, flags, abstain),
            "curves": curves(gold, probability),
        }
    return {
        "dataset": dataset,
        "results": results,
        "paired_95_percent_intervals": confidence(profiles),
        "bootstrap_unit": "source (HaluEval pair or RAGTruth QA source)",
        "bootstrap_replicates": BOOTSTRAPS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=RESULTS / "phase5-lock.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "phase5-selection.json")
    args = parser.parse_args()
    select(args.lock, args.output)


if __name__ == "__main__":
    main()
