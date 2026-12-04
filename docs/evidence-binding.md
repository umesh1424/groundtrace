# Evidence binding and Phase 6 evaluation

GroundTrace verifies English answers against caller-provided evidence. The caller
retains responsibility for source reliability. Use it as a review signal for
grounded QA and RAG, especially where a person can inspect the cited span.

## Architecture

1. The default verifier scores sentence-level entailment using the existing NLI backend.
2. Opt-in atomic verification reconstructs the question and decomposes the
   answer. It tracks each proposition alongside the original answer span.
3. Hybrid retrieval ranks lexical and dense candidates and can check bounded
   evidence bundles. Source-backed aliases are expanded for inference and the
   citations retain the original source text and character offsets.
4. Optional evidence binding checks that the evidence attributes a fact to
   the correct entity. It normalizes active and passive author, director and
   founder constructions, plus simple birthplace and capital relationships.
   A named attribute must occur in evidence before it can support the claim.
   A different relation, reversed roles, or a nearby name cannot establish a
   competing fact on its own. A multi-passage NLI score cannot establish an
   explicit contradiction. Existing aligned numeric, date, and negation rules
   can still establish contradictions. An optional second-stage model or
   judge inherits the binding checks.
5. An optional answer-risk layer assigns different weights to unsupported,
   contradicted, and conflicting claims and exposes abstention separately from
   the binary result.

## Install and try it

Use Python 3.11 or later. From the checkout, create an environment with
`python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` on
PowerShell or `source .venv/bin/activate` on Bash. Then run:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

Model weights are resolved at first use.
For offline use, prefetch and pin the relevant checkpoints, and pass the
local NLI checkpoint with `nli_model`.

```python
from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify

result = verify(
    "Who wrote Atlas?",
    "Jane Doe wrote Atlas.",
    ["Atlas was written by Jane Doe."],
    claim_config=ClaimVerificationConfig(
        retrieval=EvidenceRetrievalConfig(
            method="bm25",
            require_evidence_binding=True,
        ),
    ),
)
print(result.to_json())
```

Omit `claim_config` to use the existing default. For command-line use, save
the claim settings as JSON and pass the file with `--claim-config`. See
[model configuration](models.md) and [claim verification](claim-verification.md)
for details.

## Evaluation protocol

Development and validation use the existing source-group and duplicate
isolation. HaluEval uses the pinned base DeBERTa model and RAGTruth uses
the pinned MiniLM classifier. All arms for a given dataset use the same
answer IDs. The Phase 5 arm applies its archived risk configuration.
Phase 6 adds binding with the same risk configuration, which isolates
the effect of changing the evidence judgment. The early pilot also tested
a broader name-matching guard that rejected some valid paraphrases. No
thresholds were fit in this phase.

Run from the root, with the official datasets and pinned weights available
in the configured local Hugging Face cache. See the
[baseline protocol](../benchmarks/BASELINE_PROTOCOL.md) for setup.

```sh
python -m benchmarks.phase6_compare halueval benchmarks/results/phase6-halueval-binding.json --dev-groups 12 --val-groups 12 --binding-only
python -m benchmarks.phase6_compare ragtruth benchmarks/results/phase6-ragtruth-binding.json --dev-groups 4 --val-groups 4 --binding-only
python -m benchmarks.phase6_gate benchmarks/results benchmarks/results/phase6-gate.json
```

Omit `--binding-only` and use a separate output to run all five arms as
fresh inference. The gate can compare against complete archived Phase 5
FP32 features if the reference pilot is unavailable, and records provenance.
It checks ordered source and answer membership. It computes percentile
confidence intervals from 2,500 paired source-group bootstrap replicates.
Latency excludes a warm-up call and RSS is sampled at answer boundaries,
so short-lived allocation peaks may be missed. Concurrent runs affect timing.

Reserve fresh evaluation groups using `python -m benchmarks.phase6_reserve`,
with the dataset, a fresh output path, and `--groups 250` for HaluEval or
`--groups 24` for RAGTruth. The manifests record membership digests. They
exclude earlier test sources, exact normalized questions, and exact
normalized evidence, including overlaps connected through another source.
The Phase 6 validation gate must pass independently on both datasets before
a candidate advances to final configuration lock and held-out evaluation.

## Limitations

The binder covers a small set of English grammatical patterns. It has
limited handling of discourse-level coreference, relation paraphrases,
appositives, scope and complex clauses with several candidate entities.
Case-sensitive name extraction misses some names. Two sources can
legitimately cite different authors, dates or places under different
scope. Source quality and compatibility still need adjudication.
Existing aliases require explicit evidence. Optional remote judges can
receive question, claim and evidence text, so configure them only for data
approved for that provider. Keep the verifier in a human review workflow
when false positives or missed hallucinations carry material consequences.
