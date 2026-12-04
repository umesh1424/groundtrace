"""Render validation and sealed test PR/ROC curves from saved reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

RESULTS = Path("benchmarks/results")
DATASET_NAMES = {"halueval": "HaluEval QA", "ragtruth": "RAGTruth QA"}
COLORS = {
    "legacy": "#475569",
    "legacy_reference": "#475569",
    "atomic": "#0072B2",
    "dense": "#009E73",
    "hybrid": "#CC79A7",
    "locked_candidate": "#D55E00",
}


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def render(split: str, datasets: dict, filename: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    fig.suptitle(f"Athena Phase 5 | {split}", fontsize=16, weight="bold")
    for (dataset, config), (pr_axis, roc_axis) in zip(datasets.items(), axes, strict=True):
        curves, stats, prevalence = config
        for mode, points in curves.items():
            values = stats[mode]
            name = mode.replace("_", " ").capitalize()
            color = COLORS[mode]
            pr = points["precision_recall"]
            roc = points["roc"]
            pr_axis.step(
                pr["recall"][::-1],
                pr["precision"][::-1],
                where="pre",
                color=color,
                label=f"{name} · AP {values['auprc']:.3f}",
            )
            roc_axis.plot(
                roc["false_positive_rate"],
                roc["true_positive_rate"],
                color=color,
                label=f"{name} · AUC {values['auroc']:.3f}",
            )
        pr_axis.axhline(prevalence, linestyle=":", color="#94a3b8", label="Class prevalence")
        roc_axis.plot([0, 1], [0, 1], linestyle=":", color="#94a3b8", label="Chance")
        for axis, title, x, y in (
            (pr_axis, "Precision–recall", "Recall", "Precision"),
            (roc_axis, "ROC", "False-positive rate", "True-positive rate"),
        ):
            axis.set(
                title=f"{DATASET_NAMES[dataset]} · {title}",
                xlim=(0, 1),
                ylim=(0, 1.02),
                xlabel=x,
                ylabel=y,
            )
            axis.grid(alpha=0.18)
            axis.legend(loc="lower left", fontsize=8)
    fig.savefig(RESULTS / filename, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    selection = read("phase5-selection.json")
    validation = {}
    heldout = {}
    for d in DATASET_NAMES:
        metrics = {
            name: mode["validation"][d] for name, mode in selection["original_modes"].items()
        }
        candidate = selection["candidate"]["validation"][d]
        metrics["locked_candidate"] = candidate
        confusion = candidate["binary"]["confusion_matrix"]
        prevalence = (confusion["tp"] + confusion["fn"]) / candidate["binary"]["answers"]
        validation[d] = (selection["validation_curves"][d], metrics, prevalence)
        report = read(f"phase5-{d}-test.json")
        modes = report["results"]
        binary = modes["locked_candidate"]["binary"]
        c = binary["confusion_matrix"]
        heldout[d] = (
            {name: values["curves"] for name, values in modes.items()},
            modes,
            (c["tp"] + c["fn"]) / binary["answers"],
        )
    render("Validation", validation, "phase5-validation-curves.png")
    render("Locked held-out evaluation", heldout, "phase5-heldout-curves.png")


if __name__ == "__main__":
    main()
