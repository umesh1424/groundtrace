"""Atomic claim extraction, consistency, evidence and compatibility regressions."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from athena_verify import (
    ClaimSentenceScore,
    ClaimVerificationConfig,
    VerificationResult,
    verify,
    verify_async,
    verify_batch,
    verify_batch_async,
    verify_step,
    verify_stream,
)
from athena_verify.claim_extraction import reconstruct
from athena_verify.cli import main
from athena_verify.integrations.langchain import VerifyingLLM
from athena_verify.integrations.langgraph import make_verify_node
from athena_verify.integrations.llamaindex import VerifyingPostprocessor

CONFIG = ClaimVerificationConfig()


@pytest.fixture(autouse=True)
def model(monkeypatch):
    def predict(pairs, **kwargs):
        return [(0.99, 0.005) for _ in pairs]

    monkeypatch.setattr("athena_verify.atomic.batch_compute_nli", predict)
    monkeypatch.setattr("athena_verify.atomic.contradiction_index", lambda _: 0)


@pytest.mark.parametrize(
    ("question", "answer", "proposition"),
    [
        ("Did Maya sign the contract?", "Yes.", "Maya signed the contract"),
        ("Did Maya sign the contract?", "No.", "Maya did not sign the contract"),
        ("Are Talinum and Lathraea plants?", "yes", "Talinum and Lathraea are plants"),
        ("Who wrote The Hobbit?", "J. R. R. Tolkien", "J. R. R. Tolkien wrote The Hobbit."),
        ("When was the film released?", "1993", "the film was released in 1993."),
        ("How many stores are in the mall?", "440", "There are 440 stores in the mall."),
        ("Who is younger Ava or Maya?", "Maya", "Maya is younger than Ava."),
        ("Where was Joseph Eccles born?", "England", "Joseph Eccles was born in England."),
    ],
)
def test_short_answers_bind_the_question(question, answer, proposition):
    assert reconstruct(question, answer) == proposition


def claims(result):
    return [
        claim
        for sentence in result.sentences
        if isinstance(sentence, ClaimSentenceScore)
        for claim in sentence.claims
    ]


def test_compound_keeps_raw_offsets_and_shared_subject():
    answer = "  Acme was founded in 1990 and is based in Paris."
    result = verify("", answer, [answer], claim_config=CONFIG)
    first, second = claims(result)
    assert first.proposition == "Acme was founded in 1990"
    assert second.proposition == "Acme is based in Paris."
    for claim in (first, second):
        assert answer[claim.start : claim.end] == claim.text


@pytest.mark.parametrize(
    "answer",
    [
        "If Acme pays $1 million, it owns the plant and the agreement is binding.",
        "Acme will approve it only if Ava signs the form and Maya pays the fee.",
    ],
)
def test_conditional_claim_is_not_split_into_unqualified_assertions(answer):
    (claim,) = claims(verify("", answer, [answer], claim_config=CONFIG))
    assert claim.proposition == answer


def test_atomic_split_stops_one_supported_clause_masking_another():
    def predict(pairs, **kwargs):
        return [(0.96, 0.02) if "Maya" in claim else (0.08, 0.10) for _, claim in pairs]

    with patch("athena_verify.atomic.batch_compute_nli", side_effect=predict):
        result = verify(
            "",
            "Maya signed the contract and Ava owns the building.",
            ["Maya signed the contract."],
            claim_config=CONFIG,
        )
    assert [claim.status for claim in claims(result)] == ["SUPPORTED", "INSUFFICIENT_EVIDENCE"]
    assert not result.verification_passed


@pytest.mark.parametrize(
    ("answer", "source", "reason"),
    [
        ("The cap is $5 million.", "The cap is $2 million.", "numerical_mismatch"),
        ("The cap is $5 million.", "The cap is $2,000,000.", "numerical_mismatch"),
        ("The distance is 9 miles.", "The distance is 5 miles.", "numerical_mismatch"),
        ("The distance is 1 mile.", "The distance is 1 kilometer.", "numerical_mismatch"),
        ("The fee is $5.", "The fee is €5.", "currency_mismatch"),
        ("The policy is active.", "The policy is not active.", "negation_mismatch"),
        (
            "The book was written by Jane Park.",
            "The book was written by Mia Park.",
            "entity_substitution",
        ),
        ("Ava is younger than Maya.", "Maya is younger than Ava.", "reversed_comparison"),
        ("Ava is younger than Maya.", "Ava is older than Maya.", "reversed_comparison"),
    ],
)
def test_clear_consistency_contradiction_vetoes_high_entailment(answer, source, reason):
    result = verify("", answer, [source], claim_config=CONFIG)
    (claim,) = claims(result)
    assert claim.status == "CONTRADICTED"
    assert claim.entailment == 0.99
    assert reason in claim.consistency_findings
    assert claim.contradicting_spans[0].text == source
    assert not result.verification_passed


def test_numbers_with_different_roles_do_not_count_as_explicit_contradiction():
    answer = "The per-incident cap is $5 million."
    result = verify("", answer, ["The annual cap is $2 million."], claim_config=CONFIG)
    assert claims(result)[0].consistency_findings == []


@pytest.mark.parametrize(
    ("answer", "source"),
    [
        ("The distance is at least 5 miles.", "The distance is at least 6 miles."),
        ("The distance is about 5 miles.", "The distance is about 6 miles."),
        ("The distance is 1 mile.", "The distance is 1.6 kilometers."),
    ],
)
def test_bounds_and_rounded_conversions_do_not_force_a_contradiction(answer, source):
    result = verify("", answer, [source], claim_config=CONFIG)
    assert not claims(result)[0].consistency_findings


def test_age_comparison_uses_birth_dates_across_original_chunks():
    context = [
        "Ava Stone (born July 29, 1977) is a musician.",
        "Maya Shaw (born October 13, 1980) is a writer.",
    ]
    result = verify("", "Ava Stone is younger than Maya Shaw.", context, claim_config=CONFIG)
    (claim,) = claims(result)
    assert claim.status == "CONTRADICTED"
    assert not claim.conflict
    assert {span.chunk_idx for span in claim.contradicting_spans} == {0, 1}


def test_conflict_retains_both_evidence_spans_and_fails_safe():
    answer = "The cap is $5 million."
    context = ["  " + answer, "The cap is $2 million."]
    result = verify("", answer, context, claim_config=CONFIG)
    (claim,) = claims(result)
    assert claim.conflict
    assert not result.verification_passed
    for span in claim.supporting_spans + claim.contradicting_spans:
        assert context[span.chunk_idx][span.start : span.end] == span.text
    assert [span.chunk_idx for span in claim.supporting_spans] == [0]
    assert [span.chunk_idx for span in claim.contradicting_spans] == [1]


def test_repeated_evidence_retains_distinct_original_locations():
    source = "Maya wrote the report."
    chunk = f"  {source}\n{source}"
    result = verify("Who wrote the report?", "Maya", [chunk], claim_config=CONFIG)
    (claim,) = claims(result)
    assert [span.start for span in claim.supporting_spans] == [2, len(source) + 3]


def test_non_factual_intro_and_missing_evidence_are_distinct():
    result = verify(
        "",
        "Sure, I can help you with that! Based on the context, Ava owns the plant.",
        [],
        claim_config=CONFIG,
    )
    first, second = claims(result)
    assert first.status == "NON_FACTUAL"
    assert second.status == "INSUFFICIENT_EVIDENCE"
    assert second.text == "Ava owns the plant."


def test_blank_chunks_are_not_evidence_and_source_indices_are_preserved():
    empty = verify("", "Ava owns the plant.", ["  "], claim_config=CONFIG)
    assert claims(empty)[0].status == "INSUFFICIENT_EVIDENCE"
    assert empty.metadata["nli_pairs"] == 0
    located = verify("", "Ava owns the plant.", ["", "Ava owns the plant."], claim_config=CONFIG)
    assert [span.chunk_idx for span in claims(located)[0].supporting_spans] == [1]


def test_semantic_support_does_not_require_overlap():
    result = verify(
        "What was purchased?", "A motorcar", ["She bought an automobile."], claim_config=CONFIG
    )
    assert result.sentences[0].lexical_overlap == 0.0
    assert result.verification_passed


def test_scalar_support_backend_cannot_assert_explicit_contradiction():
    with (
        patch("athena_verify.atomic.contradiction_index", return_value=None),
        patch("athena_verify.atomic.batch_compute_nli", return_value=[(0.02, 0.98)]),
    ):
        result = verify("", "Ava signed it.", ["Ava read it."], claim_config=CONFIG)
    (claim,) = claims(result)
    assert claim.status == "INSUFFICIENT_EVIDENCE"
    assert claim.contradiction is None


@pytest.mark.asyncio
async def test_atomic_sync_async_batch_stream_serialization_and_offsets():
    question = "Who wrote it?"
    answer = "  Dr. Maya wrote it. Ava checked it."
    context = ["Maya wrote it. Ava checked it."]
    expected = verify(question, answer, context, claim_config=CONFIG)
    asynchronous = await verify_async(question, answer, context, claim_config=CONFIG)
    batch = verify_batch([question], [answer], context, claim_config=CONFIG)[0]
    batch_async = (await verify_batch_async([question], [answer], context, claim_config=CONFIG))[0]

    async def stream():
        for token in ("  Dr. ", "Maya wrote it. ", "Ava checked", " it."):
            yield token

    snapshots = [
        item async for item in verify_stream(question, stream(), context, claim_config=CONFIG)
    ]
    final = snapshots[-1]
    assert len(snapshots) == 3
    assert final.is_final and final.metadata["verification_passed"]
    for result in (asynchronous, batch, batch_async, final):
        assert result.model_dump()["sentences"] == expected.model_dump()["sentences"]
        assert all(answer[c.start : c.end] == c.text for c in claims(result))


def test_old_results_do_not_gain_claim_fields():
    with patch("athena_verify.core.batch_compute_nli", return_value=[(0.8, 0.1)]):
        result = verify("", "Ava signed it.", ["Ava signed it."])
    assert "claims" not in result.model_dump()["sentences"][0]


def test_atomic_agent_step_and_langgraph_integration():
    claim, evidence = "The cap is $5 million.", "The cap is $2 million."
    assert verify_step(claim, evidence, claim_config=CONFIG).action == "halt"
    state = make_verify_node(claim_config=CONFIG)({"claim": claim, "evidence": evidence})
    assert state["halt"]
    assert claims(state["verify_result"])[0].status == "CONTRADICTED"


def test_atomic_results_roundtrip_without_losing_claims():
    result = verify("Who wrote the book?", "Maya", ["Maya wrote the book."], claim_config=CONFIG)
    loaded = VerificationResult.model_validate_json(result.to_json())
    assert claims(loaded) == claims(result)
    assert loaded.supported == result.supported


def test_atomic_cli_json(tmp_path, monkeypatch, capsys):
    context = tmp_path / "source.txt"
    context.write_text("Maya signed the agreement.", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "athena-verify",
            "verify",
            "--answer",
            "Maya",
            "--context",
            str(context),
            "--question",
            "Who signed the agreement?",
            "--atomic-claims",
            "--json",
        ],
    )
    main()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["sentences"][0]["claims"][0]["status"] == "SUPPORTED"


def test_langchain_and_llamaindex_can_opt_in():
    llm = SimpleNamespace(predict=lambda _: "Maya")
    wrapper = VerifyingLLM(llm, claim_config=CONFIG)
    question = "Who wrote the book?"
    evidence = ["Maya wrote the book."]
    wrapper.predict(question, context=evidence)
    assert claims(wrapper.last_verification)[0].status == "SUPPORTED"

    class Response:
        metadata = {}

        def __str__(self):
            return "Maya"

    postprocessor = VerifyingPostprocessor(claim_config=CONFIG)
    postprocessor.process_response(Response(), query=question, context_nodes=evidence)
    assert claims(postprocessor.last_verification)[0].status == "SUPPORTED"
