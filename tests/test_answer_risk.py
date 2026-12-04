"""Answer aggregation, calibration and compatibility tests."""

import numpy as np
import pytest
from pydantic import ValidationError

from athena_verify import (
    AnswerRiskConfig,
    ClaimImportance,
    ClaimScore,
    ClaimVerificationConfig,
    ScoreCalibration,
    verify,
    verify_async,
    verify_batch,
    verify_stream,
)
from athena_verify.risk import score_claims
from benchmarks.datasets import Example
from benchmarks.phase5_collect import profile_features, sealed_test
from benchmarks.phase5_collect import test_examples as frozen_examples
from benchmarks.phase5_select import calibration_report, calibrators, confidence, selective_report


def claim(status, *, entailment=0.0, conflict=False, start=0):
    return ClaimScore(
        text="Claim",
        proposition="Claim",
        start=start,
        end=start + 5,
        status=status,
        entailment=entailment,
        contradiction=None,
        conflict=conflict,
    )


def test_weak_claim_does_not_veto_otherwise_supported_answer():
    verified = claim("SUPPORTED", entailment=0.93)
    uncertain = claim("INSUFFICIENT_EVIDENCE")
    settings = AnswerRiskConfig()
    assert score_claims([uncertain], settings).flagged
    decision = score_claims([verified, uncertain], settings)
    assert not decision.flagged
    assert (decision.supported, decision.insufficient) == (1, 1)


def test_contradiction_and_conflict_have_separate_decision_signals():
    settings = AnswerRiskConfig(abstain_on_conflict=True)
    contradiction = claim("CONTRADICTED")
    conflict = claim("CONTRADICTED", conflict=True)
    supported = claim("SUPPORTED")
    risk = score_claims([contradiction, supported, supported], settings)
    assert risk.flagged and risk.outcome == "FLAG" and risk.contradicted == 1
    risk = score_claims([conflict, supported], settings)
    assert risk.flagged and risk.outcome == "ABSTAIN"
    assert risk.conflicting == 1 and risk.contradicted == 0


def test_importance_rules_use_original_half_open_offsets():
    supported = claim("SUPPORTED", start=0)
    contradicted = claim("CONTRADICTED", start=10)
    settings = AnswerRiskConfig(importance=(ClaimImportance(start=11, end=14, weight=0),))
    result = score_claims([supported, contradicted], settings)
    assert not result.flagged and result.contradicted == 0
    adjacent = AnswerRiskConfig(importance=(ClaimImportance(start=5, end=10, weight=0),))
    assert score_claims([supported, contradicted], adjacent).flagged


def test_nonfactual_and_empty_answers_are_distinct():
    settings = AnswerRiskConfig(
        calibration=ScoreCalibration(method="platt", slope=0, intercept=2),
    )
    assert not score_claims([claim("NON_FACTUAL")], settings).flagged
    empty = score_claims([], settings, empty_answer=True)
    assert empty.flagged and empty.outcome == "ABSTAIN"


def test_abstention_does_not_replace_the_binary_cutoff():
    settings = AnswerRiskConfig(
        insufficient_weight=0.52, decision_threshold=0.50, abstain_margin=0.05
    )
    decision = score_claims([claim("INSUFFICIENT_EVIDENCE")], settings)
    assert decision.flagged
    assert decision.outcome == "ABSTAIN"


def test_calibration_serialization_and_interpolation():
    mapping = ScoreCalibration(method="isotonic", x=(0.2, 0.6), y=(0.1, 0.9))
    loaded = ScoreCalibration.model_validate_json(mapping.model_dump_json())
    assert loaded.probability(0) == 0.1
    assert loaded.probability(0.4) == pytest.approx(0.5)
    assert loaded.probability(1) == 0.9
    assert ScoreCalibration(method="platt", slope=2, intercept=-1).probability(0.5) == 0.5
    with pytest.raises(ValidationError):
        ScoreCalibration(method="isotonic", x=(0.6, 0.2), y=(0.1, 0.9))
    with pytest.raises(ValidationError):
        ClaimImportance(start=10, end=8, weight=1)


def test_fit_methods_and_isotonic_minimum_sample():
    values = np.linspace(0, 1, 120)
    target = values >= 0.5
    assert [cal.method for cal in calibrators(values, target)] == ["identity", "platt", "isotonic"]
    assert [cal.method for cal in calibrators(values[::2], target[::2])] == ["identity", "platt"]
    assert [cal.method for cal in calibrators(np.ones(120), target)] == ["identity"]


def test_calibration_and_selective_metrics_use_distinct_denominators():
    gold = np.array([False, True, False, True])
    probability = np.array([0.1, 0.9, 0.2, 0.8])
    result = calibration_report(gold, probability)
    assert result["auroc"] == result["auprc"] == 1.0
    assert result["brier"] == pytest.approx(0.025)
    assert result["ece"] == pytest.approx(0.15)
    report = selective_report(gold, probability >= 0.5, np.array([True, True, False, False]))
    assert report["coverage"] == 0.5
    assert report["selective_accuracy"] == 1.0
    assert report["abstained_hallucinated"] == 1


def test_paired_bootstrap_zero_difference_for_identical_predictions():
    rows = [
        {"id": "a", "source_id": "1", "gold": False, "flagged": True},
        {"id": "b", "source_id": "1", "gold": True, "flagged": True},
        {"id": "c", "source_id": "2", "gold": False, "flagged": False},
        {"id": "d", "source_id": "2", "gold": True, "flagged": False},
    ]
    profiles = {name: {"predictions": rows} for name in ("locked_candidate", "legacy_reference")}
    result = confidence(profiles)
    assert all(metric["candidate_minus_legacy"] == [0.0, 0.0] for metric in result.values())


def test_feature_cache_reuses_only_identical_fp32_pairs(monkeypatch):
    import athena_verify.core as core

    calls = []

    def model(pairs, **kwargs):
        calls.append(list(pairs))
        return [(0.1 if evidence == "Evidence" else 0.2, 0) for evidence, _ in pairs]

    def fake_feature(example, model, config):
        pairs = [("Evidence", "Claim")]
        if config is not None:
            pairs.append(("Other", "Claim"))
        return core.batch_compute_nli(pairs, model_name=model)

    monkeypatch.setattr("benchmarks.phase5_collect.batch_compute_nli", model)
    monkeypatch.setattr("benchmarks.phase5_collect.feature", fake_feature)
    demo = Example("e", "s", "Question", "Claim", ("Evidence",), False)
    phase3 = ClaimVerificationConfig()
    features = profile_features(demo, "nli", {"first": None, "second": phase3, "copy": phase3})
    assert features["first"] == [(0.1, 0)]
    assert features["second"] == features["copy"] == [(0.1, 0), (0.2, 0)]
    assert calls == [[("Evidence", "Claim")], [("Other", "Claim")]]


def test_test_runner_rejects_an_edited_lock_before_loading_the_dataset(tmp_path):
    lock = tmp_path / "phase5-lock.json"
    lock.write_text("{}", encoding="utf-8")
    (tmp_path / "phase5-lock.sha256.json").write_text('{"sha256":"wrong"}', encoding="utf-8")
    with pytest.raises(ValueError, match="locked configuration was modified"):
        sealed_test("halueval", tmp_path / "report.json", lock, offline=True)


def test_ragtruth_test_cohort_excludes_previous_smoke_source(tmp_path, monkeypatch):
    smoke = tmp_path / "smoke.json"
    smoke.write_text('{"predictions":[{"source_id":"seen"}]}', encoding="utf-8")
    monkeypatch.setattr("benchmarks.phase5_collect.RAGTRUTH_SMOKE", smoke)
    rows = [
        Example(id_, id_, "Question", "Answer", ("Evidence",), gold)
        for id_, gold in (("seen", False), ("unseen1", True), ("unseen2", False))
    ]
    assert {row.source_id for row in frozen_examples("ragtruth", {"test": rows}, 2)} == {
        "unseen1",
        "unseen2",
    }


@pytest.mark.asyncio
async def test_opt_in_risk_is_shared_across_entry_points(monkeypatch):
    def nli(pairs, **kwargs):
        return [(0.95, 0.01) if "published" in claim else (0.12, 0.12) for _, claim in pairs]

    monkeypatch.setattr("athena_verify.atomic.batch_compute_nli", nli)
    monkeypatch.setattr("athena_verify.atomic.contradiction_index", lambda _: 0)
    question, text = "", "Nora published the report. Ava owns a car."
    evidence = ["Nora published the report."]
    unchanged = verify(question, text, evidence, claim_config=ClaimVerificationConfig())
    assert not unchanged.verification_passed and "answer_risk" not in unchanged.metadata
    config = ClaimVerificationConfig(answer_risk=AnswerRiskConfig())
    direct = verify(question, text, evidence, claim_config=config)
    asynchronous = await verify_async(question, text, evidence, claim_config=config)
    batch = verify_batch(question, text, evidence, claim_config=config)[0]

    async def stream():
        yield "Nora published the "
        yield "report. Ava owns a car."

    snapshots = [
        row async for row in verify_stream(question, stream(), evidence, claim_config=config)
    ]
    for result in (direct, asynchronous, batch, snapshots[-1]):
        assert result.metadata["answer_risk"] == direct.metadata["answer_risk"]
    assert direct.verification_passed
    assert snapshots[-1].metadata["verification_passed"]
