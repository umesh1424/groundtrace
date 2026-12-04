# Phase 6 matched pilot results

**Decision:** retain the default verifier and keep evidence binding experimental.
The candidate failed the validation gate on both datasets. No final configuration
was selected. The two fresh held-out cohorts remain unscored.

All metrics below are percentages. Each development and validation pilot contains
24 answers per dataset. HaluEval contributes 12 paired source groups per split.
RAGTruth contributes four groups per split. The pilots are smaller than the prior
Phase 5 evaluation. HaluEval reference arms are fresh runs. RAGTruth reference
arms use archived FP32 features matched to the same IDs, sources and labels.

| Dataset / split | Verifier | Accuracy | Precision | Recall | F1 | FPR | Pair accuracy | TP / FP / FN / TN |
|---|---|---:|---:|---:|---:|---:|---:|---|
| HaluEval dev | Legacy | 58.3 | 54.5 | 100.0 | 70.6 | 83.3 | 16.7 | 12 / 10 / 0 / 2 |
| HaluEval dev | Phase 3 | 62.5 | 57.1 | 100.0 | 72.7 | 75.0 | 25.0 | 12 / 9 / 0 / 3 |
| HaluEval dev | Phase 4 | 58.3 | 54.5 | 100.0 | 70.6 | 83.3 | 16.7 | 12 / 10 / 0 / 2 |
| HaluEval dev | Phase 5 | 75.0 | 71.4 | 83.3 | 76.9 | 33.3 | 50.0 | 10 / 4 / 2 / 8 |
| HaluEval dev | Phase 6 | 75.0 | 71.4 | 83.3 | 76.9 | 33.3 | 50.0 | 10 / 4 / 2 / 8 |
| HaluEval val | Legacy | 50.0 | 50.0 | 66.7 | 57.1 | 66.7 | 16.7 | 8 / 8 / 4 / 4 |
| HaluEval val | Phase 3 | 58.3 | 57.1 | 66.7 | 61.5 | 50.0 | 25.0 | 8 / 6 / 4 / 6 |
| HaluEval val | Phase 4 | 62.5 | 60.0 | 75.0 | 66.7 | 50.0 | 33.3 | 9 / 6 / 3 / 6 |
| HaluEval val | Phase 5 | 66.7 | 66.7 | 66.7 | 66.7 | 33.3 | 41.7 | 8 / 4 / 4 / 8 |
| HaluEval val | Phase 6 | 70.8 | 72.7 | 66.7 | 69.6 | 25.0 | 50.0 | 8 / 3 / 4 / 9 |
| RAGTruth dev | Legacy | 54.2 | 56.5 | 92.9 | 70.3 | 100.0 | N/A | 13 / 10 / 1 / 0 |
| RAGTruth dev | Phase 3 | 54.2 | 56.5 | 92.9 | 70.3 | 100.0 | N/A | 13 / 10 / 1 / 0 |
| RAGTruth dev | Phase 4 | 50.0 | 54.5 | 85.7 | 66.7 | 100.0 | N/A | 12 / 10 / 2 / 0 |
| RAGTruth dev | Phase 5 | 37.5 | 47.1 | 57.1 | 51.6 | 90.0 | N/A | 8 / 9 / 6 / 1 |
| RAGTruth dev | Phase 6 | 41.7 | 50.0 | 57.1 | 53.3 | 80.0 | N/A | 8 / 8 / 6 / 2 |
| RAGTruth val | Legacy | 50.0 | 52.6 | 76.9 | 62.5 | 81.8 | N/A | 10 / 9 / 3 / 2 |
| RAGTruth val | Phase 3 | 58.3 | 56.5 | 100.0 | 72.2 | 90.9 | N/A | 13 / 10 / 0 / 1 |
| RAGTruth val | Phase 4 | 66.7 | 61.9 | 100.0 | 76.5 | 72.7 | N/A | 13 / 8 / 0 / 3 |
| RAGTruth val | Phase 5 | 58.3 | 61.5 | 61.5 | 61.5 | 45.5 | N/A | 8 / 5 / 5 / 6 |
| RAGTruth val | Phase 6 | 45.8 | 50.0 | 30.8 | 38.1 | 36.4 | N/A | 4 / 4 / 9 / 7 |

The HaluEval validation false-positive rate fell 8.3 percentage points versus
Phase 5, with a paired 95% interval of [−25.0, 0.0] points. No recall decisions
changed. On RAGTruth validation, recall fell 30.8 points [−50.0, 0.0] and the
false-positive rate fell 9.1 points [−25.0, 0.0]. Four RAGTruth source groups
provide limited resolution for confidence intervals.

## Evidence judgment and ablation

The wider lexical binding pilot flagged ten faithful HaluEval development
answers versus four with the Phase 5 risk engine. Both caught ten of twelve
hallucinated answers. The added false positives came from suppressed support
scores, including two well-supported paraphrases. Scoping the support guard
to parsed relations and named attributes restored the Phase 5 aggregate
development metrics. The narrowed confirmation requirement reduced false
positives by one on RAGTruth development at unchanged recall. Its much lower
RAGTruth validation recall is consistent with consequential evidence being
downgraded from explicit contradiction to insufficient evidence. An answer
can incorporate several entities and statements across sentences, making
local lexical anchors a weak proxy for a competing assertion.

The development error audit found that three of four Phase 6 HaluEval false
positives and both false negatives were scored as insufficient evidence.
All eight RAGTruth false positives had at least one contradicted claim and
two also had a conflict. Four RAGTruth false negatives contained an
insufficient claim. The other two had only supported claims. These counts
describe answer-level errors and predicted claim states. They do not identify
the gold label of each claim or citation.


HaluEval answers averaged roughly six words on validation. RAGTruth answers
averaged about 103 words. Their source evidence, NLI backbone, class prevalence
and labels also differ, so these runs cannot estimate a causal length effect.

## Model probes

On a synthetic role-change example (writing a work versus directing it),
the base DeBERTa assigned 0.937 support and the larger DeBERTa assigned 0.997
contradiction. Both predictions confuse a different predicate with a factual
judgment on the original claim. The evidence binder prevents both errors for
this parsed relationship. On the synthetic price-halving paraphrase, support
was 0.984 for the base model and 0.747 for the larger model. These examples
check specific failure modes and cannot establish comparative benchmark quality.
MiniLM likewise assigned 0.929 support to that role-change example.
MiniCheck assigned 0.048 support there, while giving the valid price
paraphrase only 0.139 support. MiniCheck is a binary support model, so
its low score supplies no explicit contradiction label.

On a matched subset of eight HaluEval answers per split, replacing the
base NLI checkpoint with the larger DeBERTa cut validation recall from
75% to 25% and FPR from 25% to zero. Adding MiniCheck as a second-stage
support check cut validation recall to 50% with zero FPR. The confusion
matrices (TP / FP / FN / TN) were 3 / 1 / 1 / 3 for base binding,
1 / 0 / 3 / 4 for the larger model, and 2 / 0 / 2 / 4 for escalation.
On development the three corresponding matrices were 4 / 1 / 0 / 3,
3 / 0 / 1 / 4, and 2 / 0 / 2 / 4. These exploratory models were compared
without refitting risk calibration. They were not advanced to larger
cohorts or RAGTruth. These cohorts are too small to infer production
latency or quality for the larger models.

See the [larger checkpoint model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli/tree/b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7).

## Runtime

For the binding arm, development CPU latency p50/p95 was 1.29/4.97 s for
HaluEval and 4.27/8.41 s for RAGTruth. The validation measurements were
1.21/2.13 s and 3.73/7.02 s. Maximum sampled process RSS on development was
1,188 MiB and 376 MiB respectively. Concurrent workloads, model loading,
and operating-system paging affect these process-level readings. Use
a fresh isolated run before interpreting latency deltas as binding overhead.

The next research steps are broader claim-to-evidence role extraction,
discourse-aware claim decomposition, independently annotated judgment errors,
and source-group scaling. Revisit per-domain calibration once the judgments
generalize. Keep the reserved cohorts sealed until a validation-qualified
configuration and reproducible model fingerprints are locked.


## Work remaining

The pilot ended at the validation quality gate. Expanded grouped
development and validation, domain- and claim-type-specific calibration,
new discourse-level extraction or alias resolution, production performance
optimization, and final held-out evaluation remain open. These gaps and
the measured recall losses rule out a production-readiness claim.
