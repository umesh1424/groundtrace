# GroundTrace

GroundTrace checks whether generated answers are grounded in supplied evidence and returns the source spans behind its judgments. The legacy sentence verifier is the default. Claim verification, hybrid retrieval, evidence binding, and risk calibration are opt-in.

```python
from athena_verify import verify

result = verify(
    question="What is the indemnification cap?",
    answer="The cap is $1M per incident, with a $5M annual aggregate.",
    context=["The cap is $1M per incident and $5M annually."],
)

for s in result.sentences:
    status = "✓" if s.supported else "✗"
    print(f"{status} {s.text}")
    for span in s.supporting_spans:
        print(f"  ← chunk[{span.chunk_idx}] {span.start}–{span.end}: {span.text!r}")
```

No document ingestion. No chunking. No agents. No database. Works identically on GPT, Claude, Gemini, Llama, Qwen, or any other model — provider-neutral by design.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Version](https://img.shields.io/badge/version-0.1.0a0-orange)

## Stop hallucinations before they cascade

In a multi-step agent, each step's output feeds the next — a single fabricated
figure propagates straight into the final answer. `verify_step()` is a circuit
breaker that halts the chain the moment a claim stops being grounded in the
evidence:

![Agent circuit-breaker demo](assets/circuit_breaker.gif)

```python
from athena_verify import verify_step

step = verify_step(claim=reasoning_step, evidence=retrieved_chunks, threshold=0.5)
if step.action == "halt":
    raise RuntimeError(f"Ungrounded claim blocked (trust={step.trust_score:.2f})")
```

Run it yourself: [`examples/agent_circuit_breaker.py`](examples/agent_circuit_breaker.py).

## How It Works

```
  LLM Answer
      │
      ▼
  Split into sentences
      │
      ▼
  ┌──────────────────────────────────────────┐
  │  For each answer sentence:               │
  │                                          │
  │  1. Split context into sentences too     │
  │  2. NLI: each ctx sentence vs answer ──► │ max entailment score
  │  3. Lexical overlap vs context       ──► │ token F1 score
  │  4. [optional] LLM judge             ──► │ SUPPORTED / UNSUPPORTED
  │  5. Combine → trust score                │
  └──────────────┬───────────────────────────┘
                 │
                 ▼
    VerificationResult
    ├─ trust_score: 0.0–1.0
    ├─ supported: [sentences that passed]
    ├─ unsupported: [sentences that failed]
    └─ verification_passed: bool
```

The verifier runs local NLI by default. Configure an optional judge to review
uncertain cases. The latency budget controls escalation eligibility. End-to-end
latency depends on the model, hardware, and evidence length.

See the [architecture](docs/architecture.md) and the
[installation and evidence-binding guide](docs/evidence-binding.md).

## Install

GroundTrace is distributed as `athena-verify`. Import it as `athena_verify`
and use `athena-verify` on the command line.

```bash
python -m pip install --pre athena-verify
```

The NLI model (DeBERTa-v3, ~1.2 GB) downloads automatically on first use.

For LLM-judge support (optional, local models via LM Studio or API):

```bash
python -m pip install --pre "athena-verify[llm]"
```

## Benchmarks

The [QA baseline protocol](benchmarks/BASELINE_PROTOCOL.md) documents the pinned
datasets and answer-level metrics used by the current runners. On 500 held-out
HaluEval QA answers under this protocol, the unchanged verifier reached **79.2%
hallucination recall**, **49.3% precision**, and an **81.6% false-positive rate**.
These results establish a new baseline. The historical 56% recall used an
unavailable split and threshold configuration. See the
[development error audit](benchmarks/DEVELOPMENT_AUDIT.md) for observed failures.

An [opt-in claim verifier](docs/claim-verification.md) checks individual
assertions and uses the question to interpret short answers. The default
sentence-level verifier remains available for existing callers and comparisons.
The [hybrid evidence engine](docs/hybrid-evidence.md) adds lexical and semantic
retrieval, multi-passage checks, and optional escalation for uncertain claims.
The [answer-risk layer](docs/answer-risk.md) adds configurable aggregation,
confidence calibration, and abstention for claim-based verification.

The Phase 5 held-out comparison measured HaluEval recall of **71.6%** and FPR of
**33.6%** for the experimental candidate. On the separate 120-answer RAGTruth
test it measured **45.2%** recall and **53.9%** FPR. The Phase 6 validation pilots
also missed the recall gate. See the [Phase 5 evaluation](docs/answer-risk.md)
and [Phase 6 report](benchmarks/PHASE6_RESULTS.md) for complete results and limitations.

This release is alpha software. Use the judgments as review signals, especially
for long responses, ambiguous evidence, and high-impact decisions. See the
[release notes](docs/phase6-release-notes.md).

### How false positives are kept low

Standalone NLI scores many faithful paraphrases as "neutral" (entailment ≈ 0)
even when the claim is fully supported. Athena recovers these without letting
hallucinations through, using three guarded signals:

- **Anaphora windowing** — a sentence opening with a referent ("This cap…", "It
  also…") is scored together with its predecessor, restoring the antecedent.
- **Contradiction-aware rescue** — a not-entailed claim is only rescued when the
  most on-topic context unit does *not* contradict it, so reversals and subtle
  contradictions stay flagged.
- **Numeric gate** — rescue requires every number in the claim to appear in the
  context, so number-substitution hallucinations ("$5M" vs a "$2M" context) are
  never rescued.

The remaining false positives are heavily-paraphrased claims with little lexical
overlap (e.g. "olive oil is drizzled on top"); enable the optional LLM-judge
escalation (`use_llm_judge=True`) for those. Athena still biases toward catching
hallucinations over passing every clean sentence — treat it as a guardrail.

**Honest competitive picture:** LettuceDetect reports higher RAGTruth *response-level F1* (79.2% overall) because it is a ModernBERT detector **fine-tuned on RAGTruth's training set** — that accuracy is real but domain-specific and doesn't transfer. Athena trades a few points of in-domain F1 for being **zero-shot (any corpus), fully local, provider-neutral, latency-bounded, and shipping per-claim source spans + an agent circuit-breaker** as a library. A fine-tuned athena backend to close the in-domain F1 gap is on the [roadmap](PLAN_NEXT.md).

**Recommendation:** Use athena as a *guardrail*, not a final gate. Flag suspicious statements for human review rather than silently dropping them.

### Comparison

| Tool | Runs locally | Provider-neutral | Latency budget knob | Per-claim spans | F1 (real) |
|------|---|---|---|---|---|
| **Athena** | Yes | Yes | Yes | Yes | TBD¹ |
| LettuceDetect | Yes | Yes | No | No | **79.2%** |
| HHEM-2.1 | Yes | Yes | No | No | ~82% |
| Ragas | Yes | No (LLM calls) | No | No | ~75% |
| Azure Groundedness | No (cloud only) | No (GPT-4o only) | No | No | ~90% |
| Vertex Grounding | No (cloud only) | No (Gemini only) | No | No | ~88% |
| Anthropic Citations | No (cloud only) | No (Claude only) | No | No | — |

¹ RAGTruth and HaluEval benchmarks pending; see `benchmarks/RESULTS.md` for download instructions.

Full methodology: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)

## How We Compare

| | Athena | Ragas | Azure Groundedness | LettuceDetect |
|---|---|---|---|---|
| **Runtime detection** | Yes | Offline eval | Yes | Offline eval |
| **Sentence-level + spans** | Yes | Answer-level | No | Span-level |
| **Works offline / local** | Yes | Yes | No (cloud) | Yes |
| **Provider-neutral** | Yes | Partial | No (GPT-4o only) | Yes |
| **Latency budget knob** | Yes | No | No | No |
| **Open source** | Yes | Yes | No | Yes |
| **No external API required** | Yes | No (LLM calls) | No | Yes |

Ragas and TruLens are great for **offline evaluation**. Azure/Vertex/Anthropic detectors work only in their own cloud. Athena is the **runtime guardrail for everywhere else** — any model, any stack, fully offline.

## Integrations

### LangChain

```python
from athena_verify.integrations.langchain import VerifyingLLM

chain = RetrievalQA.from_llm(
    VerifyingLLM(llm, retriever=retriever, on_unsupported="re-retrieve", max_retries=2),
    retriever=retriever,
)
```

### LlamaIndex

```python
from athena_verify.integrations.llamaindex import VerifyingPostprocessor

engine = index.as_query_engine(
    response_postprocessors=[VerifyingPostprocessor()]
)
```

### LangGraph (agent circuit-breaker)

```python
from athena_verify.integrations.langgraph import VerifyStepNode

graph.add_node("verify", VerifyStepNode(threshold=0.8))
```

### OpenAI / Anthropic

```python
from athena_verify import verified_completion

result = verified_completion(
    model="gpt-4o",
    question="What is the indemnification cap?",
    context=retrieved_chunks,
)
```

## API

### `verify(question, answer, context, ...)`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `question` | `str` | required | The original question |
| `answer` | `str` | required | The LLM-generated answer |
| `context` | `list[str]` | required | Retrieved context chunks |
| `nli_model` | `str` | `nli-deberta-v3-base` | Cross-encoder model |
| `use_llm_judge` | `bool` | `False` | Enable LLM judge for all sentences |
| `trust_threshold` | `float` | `0.70` | Minimum trust to pass |
| `latency_budget_ms` | `int \| None` | `None` | Hard latency cap; `≤100` skips LLM judge entirely |

Returns `VerificationResult` with `trust_score`, `sentences` (each with `supporting_spans`), `supported`, `unsupported`, and `verification_passed`.

### `verify_step(claim, evidence, threshold)`

Circuit-breaker primitive for agent pipelines:

```python
from athena_verify import verify_step

step = verify_step(
    claim="The contract was signed on 2024-01-15",
    evidence=retrieved_chunks,
    threshold=0.8,
)
# step.passed: bool, step.trust_score: float, step.action: "continue" | "halt"
if step.action == "halt":
    raise ValueError(f"Ungrounded claim blocked (trust={step.trust_score:.2f})")
```

See [`examples/agent_circuit_breaker.py`](examples/agent_circuit_breaker.py) for a full LangGraph example.

## Examples

| Example | Description |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | 5-minute getting started |
| [`examples/langchain_example.py`](examples/langchain_example.py) | LangChain RetrievalQA with self-healing re-retrieve |
| [`examples/llamaindex_example.py`](examples/llamaindex_example.py) | LlamaIndex query engine |
| [`examples/agent_circuit_breaker.py`](examples/agent_circuit_breaker.py) | LangGraph agent with `verify_step` halt |

## Documentation

- **[Security & Data Privacy](docs/security.md)** — What data leaves your machine? How to stay fully offline?
- **[Threshold Tuning](docs/tuning.md)** — How to pick `trust_threshold` for your domain (legal, support, etc.)
- **[NLI Model Trade-offs](docs/models.md)** — Speed vs accuracy: which model to use (DeBERTa, Lightweight, etc.)

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). PRs welcome — especially benchmark results, new integrations, and NLI model improvements.

## License

[MIT](LICENSE)
