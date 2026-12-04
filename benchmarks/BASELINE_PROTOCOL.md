# QA baseline protocol

The QA runners call the existing verifier using the default 0.70 answer trust threshold. They treat a failed verification as a positive hallucination prediction. RAGTruth responses with any official hallucination span are positive, including spans marked implicitly true, since the evaluation measures grounding in the supplied source. HaluEval provides one faithful answer and one hallucinated answer per QA row. Pair accuracy requires both predictions to be correct. Precision, recall, F1, accuracy, and false-positive rate are answer-level metrics. JSON uses null when a metric has a zero denominator.

## Inputs and splits

| Input | Revision |
|---|---|
| [HaluEval](https://github.com/RUCAIBox/HaluEval) | b7253db3cdaa0ab2c382f92b26b390109174f77e |
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | c103204b9ce28d6bbad859304bf30de72b8ed8fe |
| [DeBERTa-v3 Base NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-base) | 6c749ce3425cd33b46d187e45b92bbf96ee12ec7 |

HaluEval uses the QA row's Wikipedia knowledge for both candidates. RAGTruth joins QA responses with official source records and uses the numbered evidence passages. Missing, empty, or malformed required fields stop execution. Reference answers are never substituted for missing evidence.

Seed 42 assigns HaluEval source groups to roughly 60% development, 20% validation and 20% test. RAGTruth retains its official QA test split and assigns its training groups to development and validation. Responses linked by the same source ID, normalized question or normalized complete evidence text stay together. Any RAGTruth training rows in a group linked to official test are excluded and recorded. This guards against exact normalized duplication within each dataset. It does not establish the absence of paraphrased duplicates, cross-dataset overlap, or contamination in a pretrained model. Keep development error review off the test predictions and keep validation for later threshold selection.

The pinned snapshots contain 11,838 development, 4,078 validation, and 4,084 test answers in HaluEval. RAGTruth has 3,024 development, 2,010 validation, and 900 official test responses after grouping. A cross-dataset check found zero normalized question or whole-evidence matches between either test split and the other dataset's development and validation splits.

The reports contain complete split memberships, evaluated IDs, file hashes, dataset and model revisions, dependency versions, seed, decision threshold, hardware/software context, and per-answer predictions. Full runs use all selected split sources. A nonzero limit selects a deterministic sample of source IDs and retains their responses. Use the same manifests and samples for before/after comparisons.

The baseline uses the verifier's existing answer decision at a fixed threshold of 0.70. No threshold was fitted on development, validation, or test data during this baseline run. The pinned model.safetensors file has SHA-256 d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa.

## Measured HaluEval baseline

| Split | Answers | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 | False-positive rate | Pair accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | 200 | 83 | 82 | 17 | 18 | 50.5% | 50.3% | 83.0% | 62.6% | 82.0% | 14.0% |
| Test | 500 | 198 | 204 | 52 | 46 | 48.8% | 49.3% | 79.2% | 60.7% | 81.6% | 15.2% |

The runs used Python 3.12.10, PyTorch 2.15.0+cpu, sentence-transformers 6.3.0, transformers 5.26.0, and the regex parser. The [development audit](DEVELOPMENT_AUDIT.md) reviews errors separately from the test evaluation.

RAGTruth also completed a real-model smoke check on six official test responses from one source. The confusion counts were TP 0, FP 5, FN 1, TN 0. This checks dataset ingestion and inference. Its single source provides no reliable estimate of corpus-wide accuracy. Use --limit 1 --threads 3 to reproduce the smoke check.

## Run from the repository root

Use Python 3.11+ in a virtual environment. Install CPU PyTorch and then the project and its test dependencies.

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -e ".[dev]" sentencepiece protobuf
    git clone https://github.com/RUCAIBox/HaluEval.git data/halueval
    git -C data/halueval checkout --detach b7253db3cdaa0ab2c382f92b26b390109174f77e
    git clone https://github.com/ParticleMedia/RAGTruth.git data/ragtruth
    git -C data/ragtruth checkout --detach c103204b9ce28d6bbad859304bf30de72b8ed8fe
    python -m benchmarks.run_halueval --data-dir data/halueval --split development --limit 100 --threads 3 --output benchmarks/results/halueval-dev.json
    python -m benchmarks.run_ragtruth --data-dir data/ragtruth --split development --limit 6 --threads 2 --output benchmarks/results/ragtruth-dev.json
    python -m benchmarks.run_halueval --data-dir data/halueval --split test --limit 250 --threads 3 --output benchmarks/results/halueval-test.json
    python -m benchmarks.run_ragtruth --data-dir data/ragtruth --split test --limit 12 --threads 2 --output benchmarks/results/ragtruth-test.json
    python -m benchmarks.audit_errors --report benchmarks/results/halueval-dev.json --data-dir data/halueval --output benchmarks/results/halueval-audit.json
    python -m benchmarks.audit_errors --report benchmarks/results/ragtruth-dev.json --data-dir data/ragtruth --output benchmarks/results/ragtruth-audit.json
    python -m pytest -q

The HaluEval test command selects 500 answers from 250 pairs. It establishes a baseline for the new protocol because the historical run's sample IDs and threshold were unavailable. The RAGTruth command selects 12 sources from the official QA test for a local CPU run. Omit --limit for the complete official QA test. Optionally pass --offline after the pinned checkpoint is in the Hugging Face cache.
