import pytest

from athena_verify.evidence_binding import bind


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Atlas was written by Jane Doe.", "Jane Doe wrote Atlas."),
        ("Ilsa is the capital of Limora.", "Ilsa is the capital of Limora."),
    ],
)
def test_rephrased_roles_bind(claim, evidence):
    assert bind(claim, evidence).equivalent


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Atlas was written by Jane Doe.", "Jane Roe wrote Atlas."),
        ("Jane Roe wrote Atlas.", "Jane Doe wrote Atlas."),
        ("Atlas was directed by Jane Doe.", "Jane Doe wrote Atlas."),
        ("Jane Doe founded Atlas.", "Atlas founded Jane Doe."),
        ("Jane Doe founded Atlas.", "Jane Doe founded Atlas if funded."),
        ("Jane Doe founded Atlas.", "Atlas is a platform used by Jane Doe."),
        ("The winner was Jane Doe.", "The winner was Jane Roe."),
    ],
)
def test_wrong_role_cannot_be_model_support(claim, evidence):
    decision = bind(claim, evidence)
    assert not decision.support
    assert not decision.contradiction

@pytest.mark.parametrize("bound", [False, True])
def test_role_binding_filters_false_conflict_and_preserves_citation(monkeypatch, bound):
    from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify

    first = "Jane Doe wrote Atlas."
    other = "Jane Doe directed Atlas."
    passage = first + " " + other

    def predict(pairs, **kwargs):
        return [(0.96, 0.01) if premise == first else (0.03, 0.98) for premise, _ in pairs]

    monkeypatch.setattr("athena_verify.hybrid.batch_compute_nli", predict)
    monkeypatch.setattr("athena_verify.hybrid.contradiction_index", lambda _: 0)
    config = ClaimVerificationConfig(
        retrieval=EvidenceRetrievalConfig(method="bm25", require_evidence_binding=bound)
    )
    answer = "Atlas was written by Jane Doe."
    result = verify("What happened?", answer, [passage], claim_config=config)
    claim = result.sentences[0].claims[0]
    assert answer[claim.start : claim.end] == claim.text
    assert claim.status == ("SUPPORTED" if bound else "CONTRADICTED")
    assert claim.conflict is not bound
    for span in claim.supporting_spans + claim.contradicting_spans:
        assert passage[span.start : span.end] == span.text

def test_evidence_binding_config_round_trip():
    from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig

    assert EvidenceRetrievalConfig().require_evidence_binding is False
    config = ClaimVerificationConfig(
        retrieval=EvidenceRetrievalConfig(require_evidence_binding=True)
    )
    assert ClaimVerificationConfig.model_validate_json(config.model_dump_json()) == config

def test_binding_keeps_direct_negation_conflict(monkeypatch):
    from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify

    source = ["The board was authorized.", "The board was not authorized."]
    monkeypatch.setattr(
        "athena_verify.hybrid.batch_compute_nli",
        lambda pairs, **kwargs: [(0.1, 0.1)] * len(pairs),
    )
    monkeypatch.setattr("athena_verify.hybrid.contradiction_index", lambda _: 0)
    result = verify(
        "Was the board authorized?",
        source[0],
        source,
        claim_config=ClaimVerificationConfig(
            retrieval=EvidenceRetrievalConfig(method="bm25", require_evidence_binding=True)
        ),
    )
    (claim,) = result.sentences[0].claims
    assert claim.status == "CONTRADICTED"
    assert claim.conflict and claim.consistency_findings == ["negation_mismatch"]
    assert claim.contradicting_spans[0].text == source[1]

def test_combined_passage_cannot_create_explicit_nli_contradiction():
    from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig
    from athena_verify.evidence_retrieval import Premise, source_passages
    from athena_verify.hybrid import _Assessment, _record

    left, right = source_passages(["The reading was last updated.", "The reading was 400."], 480)
    claim = "The reading was last updated to 300."
    bundle = Premise(left.text + " " + right.text, left.spans + right.spans)
    settings = EvidenceRetrievalConfig(require_evidence_binding=True)
    assessment = _Assessment()
    _record(assessment, bundle, claim, (0.01, 0.99), ClaimVerificationConfig(), settings, True)
    assert assessment.uncertain
    assert assessment.max_contradiction == 0
