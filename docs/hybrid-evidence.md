# Hybrid evidence verification

Phase 4 is opt-in. Supply an EvidenceRetrievalConfig inside ClaimVerificationConfig to use the same API and result types as Phase 3. Omitting retrieval preserves the Phase 3 verifier. Omitting claim_config preserves the legacy verifier.

~~~python
from athena_verify import ClaimVerificationConfig, EvidenceRetrievalConfig, verify

result = verify(
    question="Where is the manufacturer of Solis panels based?",
    answer="Porto.",
    context=[
        "Solis panels are manufactured by Northstar Solar.",
        "Northstar Solar is headquartered in Porto.",
    ],
    claim_config=ClaimVerificationConfig(
        retrieval=EvidenceRetrievalConfig(method="hybrid", top_k=6, max_bundles=2)
    ),
)
~~~

The CLI accepts --evidence-retrieval bm25, dense, or hybrid. Dense retrieval defaults to the local all-MiniLM-L6-v2 sentence encoder. The first use may download its files. Choose a cached model path to run offline. BM25 uses no embedding model.

## Evidence and decisions

1. Split the supplied evidence into bounded, source-indexed passages. The passage span stores the exact text and half-open offsets in the corresponding original input chunk.
2. Rank passages for the claim and a separate competing-evidence query. BM25 scores distinctive words. Dense retrieval scores cosine similarity. Hybrid retrieval combines normalized BM25 and cosine scores with a configurable weight.
3. Batch the unique candidate–claim pairs and score support and contradiction separately. The lexical anchor on an NLI contradiction is configurable. Exact source-backed aliases, aligned numeric values, explicit temporal orders, and existing consistency rules can affect the verdict while retaining decisive spans and alias definitions.
4. Try bounded sets of two or three passages when the single passages leave a claim uncertain. Sets favor coverage of additional claim or question terms. The cross-encoder scores the joined text, and the result cites the individual original passages. This provides bounded evidence aggregation for multi-hop questions.
5. Optionally run a second local NLI model or an LLM judge on the strongest uncertain candidates. The LLM judge requires use_llm_judge=True and an explicit client. It sees only the selected evidence set. Escalation does not promote an already contradicted or conflicted claim.

Missing support produces INSUFFICIENT_EVIDENCE. Explicit opposing evidence produces CONTRADICTED. Independent evidence in both directions also sets the conflict flag. Both sides retain their citations and a conflict fails the answer. Retrieved candidate spans are available in the result metadata even when none earn a supporting citation.

The settings control retrieval method, dense model and revision, candidate counts, fusion weight, passage and bundle bounds, contradiction relevance, local fallback, citations, contextual reconstruction, aliases, and consistency checks. The implementation batches and deduplicates NLI calls within an answer. It uses bounded caches for repeated evidence corpora. The latency budget controls whether optional stages start, and an active model invocation runs to completion.

## Reproduce the experiments

With the datasets, Python environment and checkpoint cache from the baseline protocol, run from the repo root.

    python -m benchmarks.phase4_evidence --dataset halueval --data-dir data/halueval --output benchmarks/results/phase4-halueval-final.json --deberta --escalations
    python -m benchmarks.phase4_evidence --dataset ragtruth --data-dir data/ragtruth --output benchmarks/results/phase4-ragtruth.json --development-sources 12 --validation-sources 6

The HaluEval run uses 100 development pairs and 60 separate validation pairs. The RAGTruth run samples source IDs from the official QA development and validation partitions and evaluates all responses for each selected source. Use the same NLI checkpoint across verifier profiles within a dataset. The HaluEval command uses the Phase 3 DeBERTa checkpoint and RAGTruth uses the pinned lighter MiniLM cross-encoder. The runner never scores the frozen test split.

HaluEval and RAGTruth do not provide exact gold passage citations for this task. The separate retrieval fixture uses 12 authored cases with labeled support or counterevidence chunks, some requiring both passages. Candidate-level recall on this fixture measures retrieval behavior. It is separate from answer-level hallucination recall on official data.

The fixture uses two claim candidates and one competing-evidence candidate. Dense-only retrieval led both fixture metrics. This small annotated fixture provides a sanity check for retrieval, with limited coverage of real retrieval errors.

| Retrieval | Gold chunks found | Evidence recall | Cases with all gold chunks |
|---|---:|---:|---:|
| BM25 | 9 / 17 | 52.9% | 5 / 12 |
| Dense | 10 / 17 | 58.8% | 6 / 12 |
| Hybrid | 8 / 17 | 47.1% | 4 / 12 |

Latency is wall time per answer on CPU. RSS is sampled process working set, including runtimes, loaded models, caches and allocator memory. It is not model allocation alone. Timed baseline and full-engine arms do their own forward passes. The other ablations can reuse pair logits and their runtime is omitted. All judge inference in the benchmark runs locally.

## HaluEval results

| Split and profile | Accuracy | Precision | Recall | F1 | False-positive rate | Pair accuracy | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development legacy | 50.5% | 50.3% | 83.0% | 62.6% | 82.0% | 14.0% | 83 / 82 / 17 / 18 |
| Development Phase 3 | 64.5% | 61.1% | 80.0% | 69.3% | 51.0% | 39.0% | 80 / 51 / 20 / 49 |
| Development hybrid | 66.0% | 61.3% | 87.0% | 71.9% | 55.0% | 42.0% | 87 / 55 / 13 / 45 |
| Validation Phase 3 | 62.5% | 59.7% | 76.7% | 67.2% | 51.7% | 35.0% | 46 / 31 / 14 / 29 |
| Validation hybrid | 59.2% | 56.5% | 80.0% | 66.2% | 61.7% | 30.0% | 48 / 37 / 12 / 23 |

BM25, dense, hybrid, and hybrid without the separate counter query produced the same aggregate answer counts on development. The single-passage ablation raised recall to 90.0% and also raised the false-positive rate to 84.0%. Bounded passage sets reduced false positives within the new engine. The overall hybrid configuration still flagged more faithful answers than Phase 3 on both splits.

## RAGTruth results

The 72 answers come from 12 deterministically sampled MARCO QA sources. Twenty-three answers contain a labeled hallucination, or 31.9%, compared with 30.9% in the full development partition. This is a small source-level sample.

| Split and profile | Accuracy | Precision | Recall | F1 | False-positive rate | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|
| Development Phase 3 | 36.1% | 32.8% | 95.7% | 48.9% | 91.8% | 22 / 45 / 1 / 4 |
| Development hybrid | 31.9% | 30.9% | 91.3% | 46.2% | 95.9% | 21 / 47 / 2 / 2 |
| Validation Phase 3 | 58.3% | 53.1% | 100.0% | 69.4% | 78.9% | 17 / 15 / 0 / 4 |
| Validation hybrid | 61.1% | 54.8% | 100.0% | 70.8% | 73.7% | 17 / 14 / 0 / 5 |

Validation covers 36 responses from six separate source groups, including 17 positive responses. RAGTruth lacks paired faithful and hallucinated candidates, so pair accuracy is omitted.

On RAGTruth, BM25, dense, hybrid, and hybrid without the counter query had the same aggregate confusion counts. The single-passage profile caught all 23 hallucinated answers and flagged 48 of 49 faithful answers. Disabling the counter query reduced mean NLI pairs from 49.75 to 45.17 on this sample.

## Escalation on 24 HaluEval development pairs

| Profile | Accuracy | Precision | Recall | F1 | False-positive rate | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 56.25% | 53.8% | 87.5% | 66.7% | 75.0% | 21 / 18 / 3 / 6 |
| Hybrid with MiniLM fallback | 58.3% | 55.6% | 83.3% | 66.7% | 66.7% | 20 / 16 / 4 / 8 |
| Hybrid with FLAN-T5-small judge | 68.75% | 71.4% | 62.5% | 66.7% | 25.0% | 15 / 6 / 9 / 18 |

The local NLI fallback added 42 pairs. The FLAN-T5 judge ran 24 times. The judge reduced false alarms at the cost of six additional missed hallucinations, and both escalations retain opt-in status. Judge peak process RSS included the other models already loaded in the benchmark process.

## Development performance

| Dataset and profile | Median | p95 | Peak RSS | Mean NLI pairs per answer |
|---|---:|---:|---:|---:|
| HaluEval Phase 3 | 0.76 s | 2.19 s | 536 MiB | 2.13 |
| HaluEval hybrid | 0.98 s | 2.64 s | 614 MiB | 2.76 |
| RAGTruth Phase 3 | 12.11 s | 67.83 s | 944 MiB | 129.92 |
| RAGTruth hybrid | 4.16 s | 7.67 s | 889 MiB | 49.75 |

CPU benchmark jobs shared the local host, so the timing figures describe this run. The RAGTruth hybrid profile used 61.7% fewer NLI pairs. On HaluEval, where the evidence is usually short, bounded second-pass checks and embedding work added cost.
