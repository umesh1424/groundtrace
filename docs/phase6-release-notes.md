# GroundTrace v0.1.0-alpha

## Changes

- Added opt-in entity, relationship, and named-attribute evidence binding to
  hybrid claim verification.
- Retained answer and citation character offsets through binding and optional
  second-stage verification.
- Added source-group benchmark comparison, paired intervals, validation gates,
  and reproducible reservation of fresh held-out cohorts.
- Kept sentence-level verification as the default and retained all earlier
  claim-based configurations.

## Distribution

The GitHub release tag is `v0.1.0-alpha`. The Python distribution version is `0.1.0a0`.
The detector quality gate did not pass. Keep the experimental mode out of
default configurations. See the [installation and evaluation guide](evidence-binding.md)
for usage and limitations.

To reproduce the packaging checks in an isolated Python environment:

```sh
python -m pip install build twine
python -m build --outdir dist/phase6
python -m twine check --strict dist/phase6/*
```

Review both wheel and source archive contents before a publish operation.
The build does not distribute benchmark data, model weights, or local
environments. The repository is available under MIT. Model weights and
datasets obtained separately retain their original terms.

## Dependency review

The captured benchmark environment passed `pip check`. The Python advisory
audit reported 17 entries, including duplicate advisory identifiers, across
pip 25.0.1 and setuptools 78.1.0. The separate build environment uses pip
26.3 and setuptools 84.1.0. An audit of the captured dependency list with
those two replacements returned zero indexed advisories. The
`torch==2.15.0+cpu` distribution was absent from the PyPI advisory lookup and
was skipped. This is a point-in-time review of the captured environment.
Optional integration extras and hosted judges require separate review.

The four direct runtime dependencies declare MIT, MIT OR Apache-2.0,
Apache-2.0, and Apache-2.0 respectively for Pydantic, structlog, NLTK,
and sentence-transformers. Torch includes notices for several bundled
third-party components. Review the corresponding notices when redistributing
a bundled environment.


The pinned HaluEval and RAGTruth checkouts contain MIT license files. The
model cards for the larger NLI and specialized MiniCheck pilots declare
MIT. The MiniCheck pilot converted the publisher's pinned state dict to
safetensors using PyTorch's restricted weights-only loader. Neither model
is a package dependency.

- [DeBERTa large model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli/tree/b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7)
- [MiniCheck model card](https://huggingface.co/lytang/MiniCheck-DeBERTa-v3-Large)
