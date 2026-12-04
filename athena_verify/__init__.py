"""athena-verify: Runtime verification layer for RAG hallucination detection.

Drop-in guardrail that catches RAG hallucinations sentence-by-sentence
before they reach users.

Usage:
    from athena_verify import verify

    result = verify(
        question="What is the indemnification cap?",
        answer="The cap is $1M per incident.",
        context=retrieved_chunks,
    )

    print(result.trust_score)          # 0.0 - 1.0
    print(result.unsupported_texts)    # sentences that failed verification
"""

from athena_verify.core import (
    verified_completion,
    verify,
    verify_async,
    verify_batch,
    verify_batch_async,
    verify_step,
    verify_stream,
)
from athena_verify.llm_judge import LLMClient
from athena_verify.models import (
    Chunk,
    ClaimScore,
    ClaimSentenceScore,
    ClaimVerificationConfig,
    EvidenceRetrievalConfig,
    SentenceScore,
    StepResult,
    StreamingResult,
    SupportingSpan,
    VerificationResult,
)
from athena_verify.risk import AnswerRisk, AnswerRiskConfig, ClaimImportance, ScoreCalibration

__all__ = [
    "verify",
    "verify_async",
    "verify_batch",
    "verify_batch_async",
    "verify_step",
    "verify_stream",
    "verified_completion",
    "VerificationResult",
    "StreamingResult",
    "StepResult",
    "SentenceScore",
    "SupportingSpan",
    "Chunk",
    "ClaimScore",
    "ClaimSentenceScore",
    "ClaimVerificationConfig",
    "EvidenceRetrievalConfig",
    "AnswerRisk",
    "AnswerRiskConfig",
    "ClaimImportance",
    "ScoreCalibration",
    "LLMClient",
]

__version__ = "0.1.0a0"
