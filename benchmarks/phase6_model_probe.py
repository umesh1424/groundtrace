"""Run synthetic entailment, contradiction and neutral probes on pinned checkpoints."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from athena_verify.nli import batch_compute_nli, contradiction_index, get_nli_model
from benchmarks.baseline import hash_file
from benchmarks.phase5_collect import save

PROBES = (
    ("Jane Doe wrote Atlas.", "Atlas was written by Jane Doe.", "entailment"),
    ("Jane Doe wrote Atlas.", "Jane Doe directed Atlas.", "neutral"),
    ("Jane Doe did not write Atlas.", "Jane Doe wrote Atlas.", "contradiction"),
    ("The grant was exactly $2 million.", "The grant was exactly $5 million.", "contradiction"),
    ("The plant is in Luma.", "The plant opened in 2005.", "neutral"),
    ("The price fell from $8 to $4.", "The price was cut in half.", "entailment"),
)


def probe(model: Path, output: Path) -> None:
    import torch

    torch.set_num_threads(2)
    path = str(model.resolve(strict=True))
    scorer = get_nli_model(path)
    # Float16 checkpoint inference can be slower on CPUs without FP16 execution.
    scorer.model.float()
    detects_contradiction = contradiction_index(path) is not None
    pairs = [(evidence, claim) for evidence, claim, _ in PROBES]
    started = time.perf_counter()
    scores = batch_compute_nli(pairs, model_name=path, batch_size=8)
    seconds = time.perf_counter() - started
    save(
        output,
        {
            "checkpoint_revision": model.name,
            "checkpoint_hashes": {p.name: hash_file(p) for p in model.glob("*.safetensors")},
            "dtype": "float32",
            "inference_seconds": seconds,
            "probes": [
                {
                    "evidence": evidence,
                    "claim": claim,
                    "expected": label,
                    "support": support,
                    "contradiction": contradiction if detects_contradiction else None,
                }
                for (evidence, claim, label), (support, contradiction) in zip(
                    PROBES, scores, strict=True
                )
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not list(args.model.glob("*.safetensors")):
        parser.error("model directory must contain safetensors weights")
    probe(args.model, args.output)
