# Answer risk and calibration

Answer aggregation is opt-in and applies to the atomic and retrieval-based verifiers. Existing callers retain the legacy sentence decision or the Phase 3/4 strict claim decision when answer_risk is omitted.

~~~python
from athena_verify import AnswerRiskConfig, ClaimVerificationConfig, verify

result = verify(
    question="Who approved the contract?",
    answer="Nora approved it. The signing took place at noon.",
    context=["Nora approved the contract."],
    claim_config=ClaimVerificationConfig(
        answer_risk=AnswerRiskConfig(decision_threshold=0.50, abstain_margin=0.10)
    ),
)
decision = result.metadata["answer_risk"]
~~~

For each factual claim, the aggregator distinguishes support, insufficient evidence, explicit contradiction, and conflicting evidence. An uncertain claim contributes a graded penalty based on its entailment score. The answer combines weighted mean risk and peak risk, with separate configurable floors for explicit contradictions and conflicts. ClaimImportance rules use half-open character spans in the original answer. The highest overlapping weight applies and zero excludes a claim.

The raw risk can pass through an identity map, an affine sigmoid fitted by Platt scaling, or a fitted isotonic stepwise-linear map. The binary answer decision applies the configured threshold. The selective decision can abstain around that threshold or on conflicting evidence. It appears separately in metadata, alongside category counts and the binary flag. The existing verification_passed boolean reflects the binary decision and remains available even when the selective outcome is ABSTAIN. Empty input is rejected and abstained. Non-factual-only input contributes no hallucination claim.

The CLI accepts --claim-config with the JSON form of ClaimVerificationConfig and --nli-model with a checkpoint or cached path. Serving a fitted operating point requires the same model, quantization, and batching behavior used for calibration.

## Benchmark and lock

Phase 5 compares legacy, atomic, dense-only and hybrid modes with the same source groups within each split. HaluEval uses the pinned DeBERTa cross-encoder and RAGTruth uses the pinned MiniLM cross-encoder. All arms within a dataset use the same FP32 checkpoint, including the legacy reference. Dense retrieval uses the pinned MiniLM sentence encoder.

Development includes 140 HaluEval pairs and 12 RAGTruth QA sources. Validation includes 80 HaluEval pairs and eight RAGTruth QA sources. Profile scoring reuses FP32 scores for identical model and text pairs. Held-out inference and timing use the public verifier without the benchmark score cache. The harness pools development rows to fit calibration and keeps validation separate for selection. Isotonic fitting requires at least 100 answers, 25 per class, and eight distinct scores. AUPRC is reported as average precision. ECE uses ten equal-width bins. Coverage is the fraction of non-abstained answers, and selective accuracy uses that subset.

The validation search varies claim support, contradiction, insufficient-evidence weight, mean-risk weight, calibration, and answer threshold. A configuration qualifies only if each dataset reaches 85% recall, cuts false positives by at least five absolute points relative to matched legacy, and maintains legacy F1. If nothing qualifies, a separately labeled research configuration can be evaluated to quantify the trade-off. The library default is unaffected.

The lock records the chosen configuration, checkpoint revisions and file hashes, dataset hashes, code hashes, environment, and exact answer IDs. It preserves the historical 500 HaluEval IDs and samples 20 source groups from the official RAGTruth test partition using the fixed seed. The previously scored RAGTruth smoke source is excluded. Each dataset is evaluated in one sealed run with two predeclared arms, the locked candidate and a matched legacy reference. A receipt blocks a second invocation under the same lock. Confidence intervals use 2,500 paired source-group bootstrap resamples. HaluEval groups are question pairs and RAGTruth groups are QA sources.

~~~text
python -m benchmarks.phase5_collect collect halueval --offline --output benchmarks/results/phase5-halueval-features.json
python -m benchmarks.phase5_collect collect ragtruth --offline --output benchmarks/results/phase5-ragtruth-features.json
python -m benchmarks.phase5_select
python -m benchmarks.phase5_collect test halueval --offline --output benchmarks/results/phase5-halueval-test.json
python -m benchmarks.phase5_collect test ragtruth --offline --output benchmarks/results/phase5-ragtruth-test.json
python -m benchmarks.phase5_plots
~~~

The commands require the pinned benchmark datasets and cached models from Phase 4. Install Matplotlib in the project environment to render the curves. The lock and test commands use the original HaluEval baseline report and RAGTruth smoke report only to recover source membership.

## Development and validation findings

Each cell reports hallucination recall and false-positive rate on the same cohort.

| Profile | HaluEval dev · 280 | HaluEval val · 160 | RAGTruth dev · 72 | RAGTruth val · 48 |
|---|---:|---:|---:|---:|
| Legacy | 81.4% / 83.6% | 80.0% / 85.0% | 91.3% / 77.6% | 85.0% / 71.4% |
| Phase 3 atomic | 81.4% / 47.1% | 75.0% / 52.5% | 95.7% / 91.8% | 100.0% / 82.1% |
| Dense-only | 87.1% / 52.9% | 77.5% / 60.0% | 91.3% / 95.9% | 100.0% / 82.1% |
| Phase 4 hybrid | 87.1% / 52.9% | 77.5% / 60.0% | 91.3% / 95.9% | 100.0% / 82.1% |
| Phase 5 research configuration | 76.4% / 32.1% | 70.0% / 35.0% | 60.9% / 71.4% | 65.0% / 32.1% |

The validation search considered 9,386 nontrivial operating points. Zero qualified. The sealed research configuration uses hybrid retrieval, 0.72 claim support, 0.80 claim contradiction, 0.40 insufficient-evidence weight, and equal mean and peak weights. Its Platt sigmoid has slope 1.428634680492815 and intercept −0.957448012553945. The answer cutoff is 0.4044171161419313 and the abstention margin is 0.10.

| Calibration map | HaluEval val Brier / ECE | RAGTruth val Brier / ECE |
|---|---:|---:|
| Identity | .2927 / .2298 | .2678 / .1951 |
| Platt | .2288 / .0887 | .2144 / .0526 |
| Isotonic | .2262 / .0951 | .2076 / .0874 |

Isotonic gave the lowest validation Brier score on both cohorts. The locked Platt operating point won the decision search and had lower ECE. At a calibrated answer cutoff of 0.50, HaluEval validation recall and FPR fell to 53.8% and 22.5%. RAGTruth stayed at 65.0% and 32.1%, illustrating how clustered scores can make threshold changes behave differently across datasets.

### Development error audit

- In HaluEval, 29 of 45 false positives contained a contradiction or conflict signal. The remaining 16 contained insufficient evidence. Reviewed examples included a Grand Prix question that required connecting the winning driver to his retirement year and a sports comparison whose sources described different achievements.
- Of 33 HaluEval misses, 18 had only supported claims and 15 included insufficient evidence. In one supported-only miss, a generated park name survived because the rest of the sentence reproduced details about the correct park. A different labeled hallucination used a name variant explicitly present in the source, illustrating reference-label ambiguity.
- In RAGTruth, all 35 false positives included a contradiction or conflict signal. Nineteen included conflicts. Reviewed examples included differing definitions assembled from separate passages and model disagreement over faithful quartile explanations. Seven of nine misses included insufficient evidence. Softening the answer decision can spare faithful multi-claim answers and also let a weakly grounded detail pass.

## Sealed HaluEval test

| Arm | Accuracy | Precision | Recall | F1 | FPR | Pair accuracy | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy reference | 48.8% | 49.3% | 79.2% | 60.7% | 81.6% | 15.2% | 198 / 204 / 52 / 46 |
| Locked candidate | 69.0% | 68.1% | 71.6% | 69.8% | 33.6% | 45.2% | 179 / 84 / 71 / 166 |

The paired false-positive-rate difference was −48.0 percentage points with a 95% interval of −55.2 to −40.0. Recall changed by −7.6 points with a 95% interval of −13.2 to −2.0. Candidate AUROC was .7267, AUPRC .6843, Brier .2154, and ECE .0643. Selective accuracy was 72.5% at 73.4% coverage. The 133 abstentions included 57 hallucinated answers.

Median and p95 CPU latency were 375 and 1,213 ms for the legacy arm and 653 and 1,454 ms for the candidate. Peak process RSS was 760 MiB and 1,364 MiB respectively. Process RSS includes model weights, caches and allocator state. Timings reflect the local host during this run.

## Sealed RAGTruth test

The independent test sample covered 120 answers from 20 official QA source groups and excluded the previously scored smoke source. Thirty-one answers contained a labeled hallucination.

| Arm | Accuracy | Precision | Recall | F1 | FPR | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|
| Legacy reference | 35.0% | 26.3% | 83.9% | 40.0% | 82.0% | 26 / 73 / 5 / 16 |
| Locked candidate | 45.8% | 22.6% | 45.2% | 30.1% | 53.9% | 14 / 48 / 17 / 41 |

The paired FPR difference was −28.1 percentage points with a 95% interval of −47.2 to −8.2. Recall changed by −38.7 points with a 95% interval of −65.0 to −12.7. Candidate AUROC was .5399, AUPRC .2727, Brier .2624, and ECE .2283. Legacy measured .6704, .4251, .1990 and .1539 on those metrics. The candidate's selective accuracy was 30.0% at 58.3% coverage. Of 50 abstentions, 16 were hallucinated answers.

Median and p95 CPU latency were 5.47 and 25.89 seconds for the legacy arm and 2.52 and 5.82 seconds for the candidate. Peak process RSS was 658 and 1,001 MiB respectively. The faster candidate missed 12 more hallucinated answers and had lower F1.

The sealed evaluation supports keeping the answer-risk layer opt-in. RAGTruth test discrimination was weak and the calibration transferred poorly. Its test hallucination prevalence was 25.8%, compared with 41.7% in validation, and source-group composition also changed. A next iteration needs better claim-to-evidence binding and contradiction adjudication, especially for long responses, before reselecting on independent calibration data. Use a fresh held-out cohort for that iteration.
