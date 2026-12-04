"""Opt-in claim verification using existing NLI premises and source offsets."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, TypedDict

from athena_verify.claim_consistency import birth_comparison, compare_statement
from athena_verify.claim_extraction import DraftClaim, extract_sentences
from athena_verify.evidence_consistency import contextualize
from athena_verify.hybrid import evaluate_evidence
from athena_verify.llm_judge import LLMClient, batch_generate_revisions, batch_judge_sentences
from athena_verify.models import (
    ClaimScore,
    ClaimSentenceScore,
    ClaimStatus,
    ClaimVerificationConfig,
    SentenceScore,
    SupportingSpan,
    VerificationResult,
)
from athena_verify.nli import batch_compute_nli, contradiction_index
from athena_verify.overlap import best_overlap_score, token_f1
from athena_verify.risk import AnswerRiskConfig, assess_answer


@dataclass(frozen=True)
class Evidence:
    text: str
    span: SupportingSpan | None


class ClaimOrigin(TypedDict):
    text: str
    proposition: str
    start: int
    end: int


def _score(
    draft: DraftClaim,
    evidence: list[Evidence],
    scores: list[tuple[float, float]],
    config: ClaimVerificationConfig,
    *,
    native_contradiction: bool,
) -> ClaimScore:
    fields: ClaimOrigin = {
        "text": draft.text,
        "proposition": draft.proposition,
        "start": draft.start,
        "end": draft.end,
    }
    if draft.non_factual:
        return ClaimScore(**fields, status="NON_FACTUAL", entailment=0, contradiction=None)

    comparisons = {}
    exact_support: set[int] = set()
    if config.consistency_checks:
        proposition = draft.proposition.casefold().rstrip(".!? ")
        for idx, unit in enumerate(evidence):
            if unit.text.casefold().rstrip(".!? ") == proposition:
                exact_support.add(idx)
            reason = compare_statement(draft.proposition, unit.text)
            if reason:
                comparisons[idx] = reason
        dated = birth_comparison(draft.proposition, [unit.text for unit in evidence])
        if dated:
            supported, indices = dated
            if supported:
                exact_support.update(indices)
            else:
                comparisons.update(dict.fromkeys(indices, "reversed_birth_dates"))

    contradicted_indices = set(comparisons)
    supported_indices = set(exact_support)
    overlap = [token_f1(draft.proposition, unit.text) for unit in evidence]
    for idx, (entailment, contradiction) in enumerate(scores):
        if idx in comparisons or idx in exact_support:
            continue
        if (
            native_contradiction
            and contradiction >= config.contradiction_threshold
            and overlap[idx] >= 0.15
        ):
            contradicted_indices.add(idx)
        elif entailment >= config.support_threshold:
            supported_indices.add(idx)

    # A whole-chunk premise may score highly because it repeats part of a claim.
    # Count conflicting support only when an independent passage can substantiate it.
    independently_supported = any(evidence[idx].span is not None for idx in supported_indices)
    conflict = bool(contradicted_indices and independently_supported)
    status: ClaimStatus
    if contradicted_indices:
        status = "CONTRADICTED"
    elif supported_indices:
        status = "SUPPORTED"
    else:
        status = "INSUFFICIENT_EVIDENCE"

    def spans(indices: set[int]) -> list[SupportingSpan]:
        return [span for idx in sorted(indices) if (span := evidence[idx].span) is not None]

    return ClaimScore(
        **fields,
        status=status,
        entailment=max((score[0] for score in scores), default=0),
        contradiction=max((score[1] for score in scores), default=0)
        if native_contradiction
        else None,
        conflict=conflict,
        supporting_spans=spans(supported_indices),
        contradicting_spans=spans(contradicted_indices),
        consistency_findings=sorted(set(comparisons.values())),
    )


def claim_result(
    question: str,
    answer: str,
    sentences: list[SentenceScore],
    metadata: dict[str, Any],
    answer_risk: AnswerRiskConfig | None = None,
) -> VerificationResult:
    factual = [sentence for sentence in sentences if sentence.support_status != "NOT_A_CLAIM"]
    supported = [sentence for sentence in factual if sentence.support_status == "SUPPORTED"]
    failed = [sentence for sentence in factual if sentence.support_status != "SUPPORTED"]
    trust = (
        sum(sentence.trust_score for sentence in factual) / len(factual)
        if factual
        else float(bool(sentences))
    )
    result = VerificationResult(
        question=question,
        answer=answer,
        sentences=sentences,
        supported=supported,
        unsupported=failed,
        trust_score=trust,
        verification_passed=bool(sentences) and not failed,
        metadata=metadata,
    )
    if answer_risk is not None:
        decision = assess_answer(result, answer_risk)
        result.metadata["answer_risk"] = decision.model_dump()
        result.verification_passed = not decision.flagged
        result.trust_score = 1 - decision.probability
    return result


def _score_all_evidence(
    drafts: list[DraftClaim],
    question: str,
    chunks: list[str],
    config: ClaimVerificationConfig,
    nli_model: str,
    llm_client: LLMClient | None,
    use_llm_judge: bool,
    latency_budget_ms: int | None,
    batch_size: int,
    started: float,
) -> tuple[dict[DraftClaim, ClaimScore], int]:
    from athena_verify.core import _build_context_units

    raw_units, locations, is_span = _build_context_units(chunks)
    evidence = [
        Evidence(
            unit,
            SupportingSpan(chunk_idx=loc[0], start=loc[1], end=loc[2], text=unit) if keep else None,
        )
        for unit, loc, keep in zip(raw_units, locations, is_span, strict=True)
        if unit.strip()
    ]
    units = [unit.text for unit in evidence]
    pairs = list(dict.fromkeys((unit, draft.proposition) for draft in drafts for unit in units))
    scores = dict(
        zip(
            pairs,
            batch_compute_nli(pairs, model_name=nli_model, batch_size=batch_size) if pairs else [],
            strict=True,
        )
    )
    native = bool(pairs) and contradiction_index(nli_model) is not None
    claim_scores = {
        draft: _score(
            draft,
            evidence,
            [scores[(unit, draft.proposition)] for unit in units],
            config,
            native_contradiction=native,
        )
        for draft in drafts
    }
    uncertain = [
        draft for draft, score in claim_scores.items() if score.status == "INSUFFICIENT_EVIDENCE"
    ]
    remaining = (
        None
        if latency_budget_ms is None
        else latency_budget_ms - (time.perf_counter() - started) * 1000
    )
    if (
        use_llm_judge
        and llm_client is not None
        and evidence
        and uncertain
        and (remaining is None or remaining >= 2000 * len(uncertain))
    ):
        judged = batch_judge_sentences(
            [draft.proposition for draft in uncertain], " ".join(chunks), question, llm_client
        )
        for draft, (judge_support, _) in zip(uncertain, judged, strict=True):
            if judge_support is not None and judge_support >= config.support_threshold:
                claim_scores[draft].status = "SUPPORTED"
    return claim_scores, len(pairs)


def verify_claims(
    question: str,
    answer: str,
    chunks: list[str],
    *,
    config: ClaimVerificationConfig,
    nli_model: str,
    llm_client: LLMClient | None = None,
    suggest_revisions: bool = False,
    use_llm_judge: bool = False,
    latency_budget_ms: int | None = None,
    batch_size: int = 32,
    previous_proposition: str = "",
) -> VerificationResult:
    started = time.perf_counter()
    sentences = extract_sentences(
        question,
        answer,
        question_aware=config.question_reconstruction,
        split_compounds=config.split_compounds,
    )
    settings = config.retrieval
    if settings is not None and settings.contextual_reconstruction:
        sentences = contextualize(question, sentences, previous_proposition)
    drafts = [draft for sentence in sentences for draft in sentence.claims if not draft.non_factual]
    retrieval_metadata: dict[str, Any] = {}
    if settings is None:
        claim_scores, pair_count = _score_all_evidence(
            drafts,
            question,
            chunks,
            config,
            nli_model,
            llm_client,
            use_llm_judge,
            latency_budget_ms,
            batch_size,
            started,
        )
    else:
        run = evaluate_evidence(
            drafts,
            question,
            chunks,
            config,
            settings,
            nli_model,
            batch_size=batch_size,
            llm_client=llm_client if use_llm_judge else None,
            latency_budget_ms=latency_budget_ms,
        )
        claim_scores, pair_count = run.scores, run.nli_pairs
        retrieval_metadata = {
            "retrieval_method": settings.method,
            "evidence_bundles": run.bundles,
            "second_stage_pairs": run.second_stage_pairs,
            "judge_calls": run.judge_calls,
            "retrieved_spans": [
                {
                    "answer_start": draft.start,
                    "answer_end": draft.end,
                    "spans": [span.model_dump() for span in spans],
                }
                for draft, spans in run.retrieved.items()
            ],
        }
    result_sentences: list[SentenceScore] = []
    for idx, sentence in enumerate(sentences):
        claims = [
            _score(draft, [], [], config, native_contradiction=False)
            if draft.non_factual
            else claim_scores[draft]
            for draft in sentence.claims
        ]
        factual = [claim for claim in claims if claim.status != "NON_FACTUAL"]
        status = "NOT_A_CLAIM"
        if factual:
            if any(claim.status == "CONTRADICTED" for claim in factual):
                status = "CONTRADICTED"
            elif any(claim.status == "INSUFFICIENT_EVIDENCE" for claim in factual):
                status = "UNSUPPORTED"
            else:
                status = "SUPPORTED"
        overlap, best = best_overlap_score(sentence.text, chunks)
        result_sentences.append(
            ClaimSentenceScore(
                text=sentence.text,
                index=idx,
                claims=claims,
                nli_score=max((claim.entailment for claim in factual), default=0),
                lexical_overlap=overlap,
                best_matching_context=best,
                trust_score=min(
                    (
                        max(config.support_threshold, claim.entailment)
                        if claim.status == "SUPPORTED"
                        else 0.0
                        for claim in factual
                    ),
                    default=1,
                ),
                support_status=status,
                supporting_spans=list(
                    {
                        (span.chunk_idx, span.start, span.end): span
                        for claim in claims
                        for span in claim.supporting_spans
                    }.values()
                ),
            )
        )

    result = claim_result(
        question,
        answer,
        result_sentences,
        {
            "verification_mode": "hybrid_evidence" if settings is not None else "atomic_claims",
            "nli_model": nli_model,
            "claim_config": config.model_dump(exclude_none=True),
            "nli_pairs": pair_count,
            **retrieval_metadata,
            "latency_ms": (time.perf_counter() - started) * 1000,
        },
        config.answer_risk,
    )
    if suggest_revisions and llm_client is not None and result.unsupported:
        corrections = batch_generate_revisions(
            result.unsupported_texts, " ".join(chunks), question, llm_client
        )
        for flagged_sentence, correction in zip(result.unsupported, corrections, strict=True):
            flagged_sentence.suggested_fix = correction
        result.suggested_revision = " ".join(s.suggested_fix or s.text for s in result.sentences)
    return result
