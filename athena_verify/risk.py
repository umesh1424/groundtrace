"""Opt-in answer risk scoring and portable probability calibration."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from athena_verify.models import ClaimScore, VerificationResult


class ScoreCalibration(BaseModel):
    """Store fitted parameters without requiring a training library at inference."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    method: Literal["identity", "platt", "isotonic"] = "identity"
    slope: float = Field(default=1.0, ge=0)
    intercept: float = 0.0
    x: tuple[float, ...] = ()
    y: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _check_points(self) -> ScoreCalibration:
        if self.method == "isotonic" and (
            not self.x
            or len(self.x) != len(self.y)
            or not all(0 <= value <= 1 for value in (*self.x, *self.y))
            or any(a >= b for a, b in zip(self.x, self.x[1:], strict=False))
            or any(a > b for a, b in zip(self.y, self.y[1:], strict=False))
        ):
            raise ValueError("isotonic calibration requires ordered points in [0, 1]")
        return self

    def probability(self, score: float) -> float:
        if self.method == "platt":
            value = max(-700.0, min(700.0, self.slope * score + self.intercept))
            return 1 / (1 + math.exp(-value))
        if self.method == "isotonic":
            right = bisect_right(self.x, score)
            if right == 0:
                return self.y[0]
            if right == len(self.x):
                return self.y[-1]
            left = right - 1
            fraction = (score - self.x[left]) / (self.x[right] - self.x[left])
            return self.y[left] + fraction * (self.y[right] - self.y[left])
        return score


class ClaimImportance(BaseModel):
    """Weight claims overlapping a half-open character span in the original answer."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    weight: float = Field(ge=0, le=5)

    @model_validator(mode="after")
    def _check_interval(self) -> ClaimImportance:
        if self.end <= self.start:
            raise ValueError("end must exceed start")
        return self


class AnswerRiskConfig(BaseModel):
    """Configure answer aggregation, probability mapping, and abstention."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    insufficient_weight: float = Field(default=0.60, ge=0, le=1)
    contradiction_weight: float = Field(default=1.0, ge=0, le=1)
    conflict_weight: float = Field(default=0.85, ge=0, le=1)
    mean_weight: float = Field(default=0.60, ge=0, le=1)
    decision_threshold: float = Field(default=0.50, gt=0, le=1)
    abstain_margin: float = Field(default=0, ge=0, le=0.5)
    abstain_on_conflict: bool = False
    importance: tuple[ClaimImportance, ...] = ()
    calibration: ScoreCalibration = Field(default_factory=ScoreCalibration)


class AnswerRisk(BaseModel):
    """Binary decision and a separate selective outcome for the same answer."""

    raw_score: float
    probability: float
    flagged: bool
    outcome: Literal["PASS", "FLAG", "ABSTAIN"]
    supported: int = 0
    insufficient: int = 0
    contradicted: int = 0
    conflicting: int = 0


def _importance(claim: ClaimScore, config: AnswerRiskConfig) -> float:
    return max(
        (
            scope.weight
            for scope in config.importance
            if scope.start < claim.end and claim.start < scope.end
        ),
        default=1.0,
    )


def score_claims(
    claims: list[ClaimScore], config: AnswerRiskConfig, *, empty_answer: bool = False
) -> AnswerRisk:
    counts = {"supported": 0, "insufficient": 0, "contradicted": 0, "conflicting": 0}
    risks = []
    hard_risk = 0.0
    for claim in claims:
        if claim.status == "NON_FACTUAL":
            continue
        weight = _importance(claim, config)
        if not weight:
            continue
        if claim.conflict:
            category, risk = "conflicting", config.conflict_weight
        elif claim.status == "CONTRADICTED":
            category, risk = "contradicted", config.contradiction_weight
        elif claim.status == "INSUFFICIENT_EVIDENCE":
            category = "insufficient"
            risk = config.insufficient_weight * (1 - 0.6 * max(0.0, min(1.0, claim.entailment)))
        else:
            category, risk = "supported", 0.0
        counts[category] += 1
        positional_risk = risk * min(1.0, weight)
        if category in ("contradicted", "conflicting"):
            hard_risk = max(hard_risk, positional_risk)
        risks.append((risk, weight, positional_risk))

    raw = 0.5 if empty_answer else 0.0
    if risks:
        average = sum(risk * weight for risk, weight, _ in risks) / sum(
            weight for _, weight, _ in risks
        )
        peak = max(positional for _, _, positional in risks)
        raw = max(hard_risk, config.mean_weight * average + (1 - config.mean_weight) * peak)
    probability = config.calibration.probability(raw)
    flagged = empty_answer or (bool(risks) and probability >= config.decision_threshold)
    abstain = (
        empty_answer
        or (config.abstain_on_conflict and counts["conflicting"] > 0)
        or (
            bool(risks)
            and config.abstain_margin > 0
            and abs(probability - config.decision_threshold) <= config.abstain_margin
        )
    )
    return AnswerRisk(
        raw_score=raw,
        probability=probability,
        flagged=flagged,
        outcome="ABSTAIN" if abstain else ("FLAG" if flagged else "PASS"),
        **counts,
    )


def assess_answer(result: VerificationResult, config: AnswerRiskConfig) -> AnswerRisk:
    from athena_verify.models import ClaimSentenceScore

    claims = [
        claim
        for sentence in result.sentences
        if isinstance(sentence, ClaimSentenceScore)
        for claim in sentence.claims
    ]
    return score_claims(claims, config, empty_answer=not result.sentences)
