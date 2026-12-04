"""Regression tests for Phase 4 retrieval, reasoning and source provenance."""

import pytest

from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify, verify_stream
from athena_verify.claim_extraction import extract_sentences
from athena_verify.evidence_consistency import AliasIndex, contextualize, extended_contradiction
from athena_verify.evidence_retrieval import (
    BM25,
    _cached_embeddings,
    bundles,
    retrieve,
    source_passages,
)


def settings(**kwargs):
    return EvidenceRetrievalConfig.model_validate({"method": "bm25", **kwargs})


def config(**kwargs):
    return ClaimVerificationConfig(retrieval=settings(**kwargs))


@pytest.fixture
def nli(monkeypatch):
    def scores(pairs, **kwargs):
        return [(0.12, 0.10) for _ in pairs]

    monkeypatch.setattr("athena_verify.hybrid.batch_compute_nli", scores)
    monkeypatch.setattr("athena_verify.hybrid.contradiction_index", lambda _: 0)


def test_bm25_weights_rare_terms_over_repeated_common_terms():
    index = BM25(("scope scope scope", "scope telescope", "scope budget"))
    scores = index.score("scope telescope")
    assert scores[1] > max(scores[0], scores[2])


def test_lexical_dense_and_fused_rank_distinct_candidates(monkeypatch):
    sources = source_passages(
        [
            "The manager signed the order.",
            "The director authorized the purchase.",
            "The wind overturned the sign.",
        ],
        100,
    )
    monkeypatch.setattr(
        "athena_verify.evidence_retrieval._dense_scores",
        lambda docs, queries, cfg: [[0.15, 0.95, 0.1] for _ in queries],
    )
    claim = ["The manager signed the order."]
    assert retrieve(sources, claim, "", settings(top_k=1))[0].support == (0,)
    assert retrieve(sources, claim, "", settings(method="dense", top_k=1))[0].support == (1,)
    hybrid = settings(method="hybrid", top_k=1, dense_weight=0.9)
    assert retrieve(sources, claim, "", hybrid)[0].support == (1,)


def test_counter_query_can_retrieve_a_competing_answer():
    passages = source_passages(
        ["The annual cap is $5 million.", "The cap per incident is $2 million."], 100
    )
    (evidence,) = retrieve(
        passages,
        ["The annual cap is $5 million."],
        "What is the cap per incident?",
        settings(top_k=1, contradiction_k=1),
    )
    assert evidence.support == (0,)
    assert evidence.contradiction == (1,)


def test_dense_document_cache_separates_models(monkeypatch):
    calls = []

    def encode(model, revision, docs):
        calls.append((model, revision, docs))
        return object()

    monkeypatch.setattr("athena_verify.evidence_retrieval._encode", encode)
    _cached_embeddings.cache_clear()
    docs = ("Source passage.",)
    first = _cached_embeddings("first", "rev", docs)
    assert _cached_embeddings("first", "rev", docs) is first
    assert _cached_embeddings("second", "rev", docs) is not first
    assert len(calls) == 2
    _cached_embeddings.cache_clear()


def test_original_offsets_survive_joined_articles_and_bounded_passages():
    chunk = "  Evidence ends here.Another source begins. " + "Detail " * 40
    pieces = source_passages([chunk], 96)
    assert len(pieces) >= 4
    assert all(len(piece.text) <= 96 for piece in pieces)
    assert any(piece.text == "Another source begins." for piece in pieces)
    for piece in pieces:
        (span,) = piece.spans
        assert chunk[span.start : span.end] == piece.text == span.text


def test_bundle_caps_and_original_citations():
    chunks = [
        "Ibis works for Red Rocket.",
        "Red Rocket is headquartered in Osaka.",
        "The head office moved from Toronto.",
    ]
    passages = source_passages(chunks, 96)
    joined = bundles(
        passages,
        (0, 1, 2),
        "Where is Ibis's company headquartered?",
        settings(max_bundle_members=2, max_bundles=1, max_bundle_chars=96),
    )
    assert len(joined) == 1
    assert len(joined[0].text) <= 96
    assert len(joined[0].spans) == 2
    assert all(chunks[c.chunk_idx][c.start : c.end] == c.text for c in joined[0].spans)


def test_multi_hop_uses_both_passages_only_for_uncertain_claim(nli, monkeypatch):
    context = ["Ibis works for Red Rocket.", "Red Rocket is headquartered in Osaka."]

    def predict(pairs, **kwargs):
        return [
            (0.96, 0.02) if "Ibis works" in source and "in Osaka" in source else (0.19, 0.10)
            for source, _ in pairs
        ]

    monkeypatch.setattr("athena_verify.hybrid.batch_compute_nli", predict)
    claim = "Ibis works for a company headquartered in Osaka."
    result = verify("", claim, context, claim_config=config())
    assert result.verification_passed
    assert result.metadata["evidence_bundles"] == 1
    (supported,) = result.sentences[0].claims
    assert {span.chunk_idx for span in supported.supporting_spans} == {0, 1}
    single = verify("", claim, context, claim_config=config(max_bundles=0))
    assert single.sentences[0].claims[0].status == "INSUFFICIENT_EVIDENCE"


def test_conflict_fails_even_with_higher_entailment(nli, monkeypatch):
    def predict(pairs, **kwargs):
        return [(0.99, 0.01) if "approved the sale" in p else (0.02, 0.96) for p, _ in pairs]

    monkeypatch.setattr("athena_verify.hybrid.batch_compute_nli", predict)
    source = ["The board approved the sale.", "The board did not authorize the sale."]
    result = verify("Did the board authorize the sale?", "Yes.", source, claim_config=config())
    (claim,) = result.sentences[0].claims
    assert claim.entailment == 0.99
    assert claim.status == "CONTRADICTED" and claim.conflict
    assert not result.verification_passed
    assert claim.supporting_spans[0].text == source[0]
    assert claim.contradicting_spans[0].text == source[1]
    assert result.metadata["evidence_bundles"] == 0


def test_alias_provenance_and_ambiguity(nli):
    chunks = [
        "Metro Transit Authority (MTA) operates in Kera.",
        "The Metro Transit Authority manages the tram.",
    ]
    result = verify("", "The MTA manages the tram.", chunks, claim_config=config())
    (claim,) = result.sentences[0].claims
    assert claim.status == "SUPPORTED"
    assert {span.chunk_idx for span in claim.supporting_spans} == {0, 1}
    for span in claim.supporting_spans:
        assert chunks[span.chunk_idx][span.start : span.end] == span.text
    expanded = source_passages(chunks + ["Mining Trade Association (MTA) was registered."], 100)
    assert AliasIndex(expanded).resolve("MTA manages the tram.")[0] == "MTA manages the tram."


def test_named_alias_accepts_common_punctuation():
    passages = source_passages(["Nora Bell, also known as Nora Cruz, served as mayor."], 100)
    assert AliasIndex(passages).resolve("Nora Cruz held office.")[0] == "Nora Bell held office."


@pytest.mark.parametrize(
    ("target", "evidence", "reason"),
    [
        (
            "The hearing happened on 2020-06-01.",
            "The hearing happened on June 2, 2020.",
            "temporal_date_mismatch",
        ),
        (
            "Launch occurred before the demo.",
            "Launch occurred after the demo.",
            "reversed_temporal_relation",
        ),
        ("The fee equals $5 million.", "The fee is $2 million.", "numerical_mismatch"),
        ("A weighs more than B.", "B weighs more than A.", "reversed_quantitative_relation"),
        (
            "The term runs from 2020-06-01 to July 1, 2021.",
            "The term runs from June 1, 2020 to 2021-07-01.",
            None,
        ),
    ],
)
def test_temporal_checks(target, evidence, reason):
    assert extended_contradiction(target, evidence) == reason


def test_equivalent_value_formats_are_grounded_even_when_nli_is_uncertain(nli):
    result = verify(
        "", "The fee equals $5 million.", ["The fee is $5,000,000."], claim_config=config()
    )
    assert result.verification_passed


def test_contextual_questions_preserve_relation_and_answer_span():
    question = "Which team did Nora join in 2021?"
    sentences = extract_sentences(question, "Hawks", question_aware=True, split_compounds=True)
    (updated,) = contextualize(question, sentences)
    (claim,) = updated.claims
    assert claim.proposition == "Nora joined Hawks in 2021."
    assert (claim.text, claim.start, claim.end) == ("Hawks", 0, 5)


def test_ambiguous_context_does_not_force_an_antecedent():
    answer = "Nora signed the agreement with Zoya. She later left."
    sentences = extract_sentences("", answer, question_aware=True, split_compounds=True)
    assert contextualize("", sentences)[-1].claims[0].proposition == "She later left."


def test_second_stage_is_bounded_and_preserves_evidence(nli, monkeypatch):
    calls = []

    def predict(pairs, model_name, **kwargs):
        calls.append((model_name, len(pairs)))
        return [(0.94, 0.02) if model_name == "backup" else (0.4, 0.02) for _ in pairs]

    monkeypatch.setattr("athena_verify.hybrid.batch_compute_nli", predict)
    result = verify(
        "",
        "Nora signed the agreement.",
        ["Nora approved the contract.", "Nora read it."],
        claim_config=config(second_stage_model="backup", second_stage_candidates=1, max_bundles=0),
    )
    assert result.verification_passed
    assert calls[-1] == ("backup", 1)
    assert result.metadata["second_stage_pairs"] == 1
    assert result.sentences[0].claims[0].supporting_spans


def test_judge_is_opt_in_and_receives_bounded_source(nli):
    class Judge:
        prompts = []

        def complete(self, prompt):
            self.prompts.append(prompt)
            return "SUPPORTED"

    judge = Judge()
    inputs = ("Did Nora sign?", "Yes", ["Nora read it.", "Zoya signed."])
    settings = config(top_k=1, contradiction_k=0, max_bundles=0, second_stage_candidates=1)
    off = verify(*inputs, claim_config=settings, llm_client=judge)
    assert not off.verification_passed
    assert judge.prompts == []
    budgeted = verify(
        *inputs, claim_config=settings, llm_client=judge, use_llm_judge=True, latency_budget_ms=0
    )
    assert not budgeted.verification_passed
    on = verify(*inputs, claim_config=settings, llm_client=judge, use_llm_judge=True)
    assert on.verification_passed
    assert len(judge.prompts) == on.metadata["judge_calls"] == 1
    assert ("Nora read it." in judge.prompts[0]) != ("Zoya signed." in judge.prompts[0])


def test_judge_does_not_override_symbolic_contradiction(nli):
    class Judge:
        def complete(self, prompt):
            pytest.fail("Explicit contradiction should not escalate")

    result = verify(
        "",
        "The cap is $5 million.",
        ["The cap is $2 million."],
        claim_config=config(),
        llm_client=Judge(),
        use_llm_judge=True,
    )
    assert result.sentences[0].claims[0].status == "CONTRADICTED"


def test_optional_judge_failure_leaves_claim_uncertain(nli):
    class Judge:
        def complete(self, prompt):
            raise RuntimeError("unavailable")

    result = verify(
        "",
        "Nora signed it.",
        ["Nora read it."],
        claim_config=config(),
        llm_client=Judge(),
        use_llm_judge=True,
    )
    assert result.sentences[0].claims[0].status == "INSUFFICIENT_EVIDENCE"


def test_duplicate_inference_pairs_are_deduplicated(nli):
    result = verify("", "The report is final.", ["The report is final."] * 5, claim_config=config())
    assert result.verification_passed
    assert result.metadata["nli_pairs"] == 1


@pytest.mark.asyncio
async def test_stream_preserves_contextual_propositions_and_offsets(nli):
    answer = "  Nora signed the contract. She later confirmed the result."
    context = ["Nora signed the contract.", "Nora later confirmed the result."]

    async def stream():
        yield answer[:30]
        yield answer[30:]

    expected = verify("", answer, context, claim_config=config())
    final = [item async for item in verify_stream("", stream(), context, claim_config=config())][-1]
    assert final.metadata["verification_mode"] == "hybrid_evidence"
    assert final.sentences == expected.sentences
    spans = final.metadata["retrieved_spans"]
    assert spans[1]["answer_start"] == answer.index("She")
