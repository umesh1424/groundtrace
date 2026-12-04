# Opt-in claim verification

Pass ClaimVerificationConfig to verify, verify_async, verify_batch, verify_batch_async, verify_stream, verify_step, or verified_completion. The CLI option is --atomic-claims. LangChain, LlamaIndex, LangGraph, and CrewAI adapters accept the same configuration. Existing callers continue to use the sentence verifier by default.

~~~python
from athena_verify import ClaimVerificationConfig, verify

result = verify(
    question="When was the film released?",
    answer="1993.",
    context=["The film was released in 1993."],
    claim_config=ClaimVerificationConfig(),
)
~~~

Each sentence retains its existing fields. Opt-in sentence scores also contain claims. A claim records its exact answer substring, reconstructed proposition, zero-based half-open answer character offsets, verdict, and supporting or contradicting evidence spans. Evidence spans use zero-based half-open offsets in the original supplied chunks. A whole-chunk model score can inform a verdict without producing a precise sentence citation.

Claim verdicts are SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, and NON_FACTUAL. A contradictory claim can carry a conflict flag when an independent evidence sentence also supports it. A conflict fails verification. The answer passes if every factual claim is supported. The sentence summary uses the legacy labels so existing result consumers can still recognize supported and unsupported sentences.

The extractor uses conservative English patterns. It handles common question forms, short slots, and coordinated factual clauses, including supported shared-subject constructions. It leaves conditionals together and preserves the raw qualifier and negation text. It has no general parser or entity linker. Complex questions may receive a question-and-answer paraphrase, and cross-sentence coreference and non-English forms are limited.

The verifier uses local entailment and contradiction from the existing cross-encoder. Lexical overlap is diagnostic and helps gate model-only contradiction on relevant evidence. It does not lower a positive entailment score for a paraphrase. Explicit matching detects supported classes of entity substitutions, numeric and unit mismatches, direct negation, reversed comparisons, and age order when uniquely anchored birth dates are available. The numeric rule abstains on bounds and approximate quantities and allows minor rounding in supported unit conversions. A scalar grounding model cannot claim a model-derived contradiction. An optional configured LLM judge can handle uncertain claims without overriding explicit contradictions. The local mode is used in the Phase 3 benchmarks.

ClaimVerificationConfig controls support_threshold and contradiction_threshold. The legacy trust_threshold and weights parameters continue to apply to the default sentence verifier. The opt-in defaults are 0.72 and 0.90 respectively. The validation experiment records its selected configuration separately from these defaults.

## Reproduce the Phase 3 experiment

Run from the repository root with the environment and pinned datasets in the [baseline protocol](../benchmarks/BASELINE_PROTOCOL.md).

    python -m benchmarks.phase3_claims --data-dir data/halueval --output benchmarks/results/phase3-final.json

The runner compares legacy verification and the opt-in components on the same 40 development pairs. It sweeps support and contradiction thresholds on a separate sample of 60 validation pairs and leaves the frozen test predictions untouched. Development latency is measured on the legacy and full atomic paths with a loaded CPU model. Ablations and threshold sweeps can reuse NLI scores, so their wall times are not used for performance comparison.

## Phase 3 measurements

| Cohort and configuration | Accuracy | Precision | Recall | F1 | False-positive rate | Pair accuracy | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development legacy | 51.25% | 50.7% | 85.0% | 63.6% | 82.5% | 12.5% | 34 / 33 / 6 / 7 |
| Development atomic defaults | 60.0% | 56.9% | 82.5% | 67.3% | 62.5% | 30.0% | 33 / 25 / 7 / 15 |
| Validation legacy | 49.2% | 49.5% | 81.7% | 61.6% | 83.3% | 10.0% | 49 / 50 / 11 / 10 |
| Validation atomic defaults | 62.5% | 59.7% | 76.7% | 67.2% | 51.7% | 35.0% | 46 / 31 / 14 / 29 |
| Validation F1 candidate at 0.55 / 0.90 | 64.2% | 61.3% | 76.7% | 68.1% | 48.3% | 35.0% | 46 / 29 / 14 / 31 |
| Validation recall candidate at 0.92 / 0.90 | 59.2% | 56.5% | 80.0% | 66.2% | 61.7% | 26.7% | 48 / 37 / 12 / 23 |

None of the 21 validation configurations preserved the measured legacy recall or met all Phase 3 objectives. The F1 candidate was selected as a trade-off within the false-positive ceiling. The built-in defaults remain unchanged. On development, removing question reconstruction added two false positives and left recall unchanged. Removing compound splitting or consistency checks produced the same aggregate confusion counts on this sample. Controlled regression tests exercise those mechanisms directly.

On the measured CPU development run, median latency was 318 ms for legacy and 349 ms for atomic verification. The 95th percentile was 967 ms and 1,079 ms respectively. Mean NLI pairs per answer increased from 2.175 to 2.250. These measurements cover HaluEval QA evidence and exclude model download, model loading, and remote judges.
