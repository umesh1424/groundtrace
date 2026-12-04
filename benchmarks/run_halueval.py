"""Evaluate the unchanged Athena verifier on official halueval QA data."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.baseline import DEFAULT_MODEL, evaluate, main, metrics
from benchmarks.datasets import load_halueval as load_halueval


def evaluate_halueval(examples, nli_model=DEFAULT_MODEL, trust_threshold=0.70):
    """Evaluate normalized QA examples with answer-level metrics."""
    from athena_verify import verify

    return metrics(evaluate(examples, verify, model=nli_model, threshold=trust_threshold))


if __name__ == "__main__":
    main("halueval")
