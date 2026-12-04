"""Schema, split, metric, and CLI regressions for the QA benchmark."""

import json
import subprocess
import sys

import pytest

from benchmarks.audit_errors import sample_errors
from benchmarks.baseline import evaluate, metrics
from benchmarks.datasets import Example, load_halueval, load_ragtruth, split_examples


def write_rows(path, *rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_halueval_official_json_lines_and_pair(tmp_path):
    write_rows(
        tmp_path / "qa_data.json",
        {
            "knowledge": "Evidence",
            "question": "Which?",
            "right_answer": "A",
            "hallucinated_answer": "B",
        },
    )
    right, wrong = load_halueval(tmp_path)
    assert right.question == wrong.question == "Which?"
    assert right.context == wrong.context == ("Evidence",)
    assert right.pair_id == wrong.pair_id
    assert not right.hallucinated
    assert wrong.hallucinated


def test_halueval_rejects_missing_evidence(tmp_path):
    write_rows(
        tmp_path / "qa_data.json",
        {"question": "Which?", "right_answer": "A", "hallucinated_answer": "B"},
    )
    with pytest.raises(ValueError, match="knowledge|context"):
        load_halueval(tmp_path)


def test_ragtruth_joins_sources_and_validates_spans(tmp_path):
    write_rows(
        tmp_path / "source_info.jsonl",
        {
            "source_id": "s1",
            "task_type": "QA",
            "source_info": {"question": "Which?", "passages": "passage 1: A.\n passage 2: B."},
        },
    )
    response = {"id": "r1", "source_id": "s1", "split": "test", "response": "Wrong"}
    label = {"start": 0, "end": 5, "label_type": "Evident Baseless Info"}
    write_rows(tmp_path / "response.jsonl", {**response, "labels": [label]})
    (example,) = load_ragtruth(tmp_path)
    assert example.context == ("passage 1: A.", "passage 2: B.")
    assert example.gold_spans == (label,)
    assert example.hallucinated
    write_rows(tmp_path / "response.jsonl", {**response, "labels": [{**label, "end": 6}]})
    with pytest.raises(ValueError, match="span offsets"):
        load_ragtruth(tmp_path)


def test_official_test_excludes_transitively_related_train_rows():
    examples = [
        Example("1", "s1", "Which one?", "a", ("Evidence A",), False, "test"),
        Example("2", "s2", "which one", "b", ("Evidence B",), False, "train"),
        Example("3", "s3", "Something else?", "c", ("Evidence B",), True, "train"),
    ]
    splits, excluded = split_examples(examples, 42)
    assert [row.id for row in splits["test"]] == ["1"]
    assert sorted(excluded) == ["2", "3"]
    assert not splits["development"] and not splits["validation"]


def test_halueval_splits_are_repeatable_and_keep_pairs_together():
    examples = [
        Example(
            f"{pair}:{label}",
            str(pair),
            f"Question {pair}",
            "answer",
            (f"Evidence {pair}",),
            label,
            pair_id=str(pair),
        )
        for pair in range(50)
        for label in (False, True)
    ]
    splits, excluded = split_examples(examples, 42)
    assert (splits, excluded) == split_examples(examples, 42)
    seen = set()
    for rows in splits.values():
        assert rows
        sources = {row.source_id for row in rows}
        assert seen.isdisjoint(sources)
        assert len(rows) == 2 * len(sources)
        seen.update(sources)
    assert len(seen) == 50


def test_metrics_count_answers_and_pairs_separately():
    rows = [
        {"gold": False, "flagged": False, "pair_id": "a"},
        {"gold": True, "flagged": True, "pair_id": "a"},
        {"gold": False, "flagged": True, "pair_id": "b"},
        {"gold": True, "flagged": True, "pair_id": "b"},
        {"gold": False, "flagged": False, "pair_id": "c"},
        {"gold": True, "flagged": False, "pair_id": "c"},
    ]
    actual = metrics(rows)
    assert actual["confusion_matrix"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}
    for metric in ("accuracy", "precision", "recall", "f1"):
        assert actual[metric] == pytest.approx(2 / 3)
    assert actual["pair_accuracy"] == actual["false_positive_rate"] == pytest.approx(1 / 3)


def test_evaluation_uses_answer_decision():
    from types import SimpleNamespace

    example = Example("1", "s", "Which?", "A.", ("Evidence",), True)

    def verify(**kwargs):
        assert kwargs["context"] == ["Evidence"]
        return SimpleNamespace(verification_passed=True, trust_score=0.52, sentences=[])

    (row,) = evaluate([example], verify, model="mock", threshold=0.70)
    assert row["gold"]
    assert not row["flagged"]


def test_error_audit_rejects_test_predictions():
    with pytest.raises(ValueError, match="development report"):
        sample_errors({"split": "test"}, 1)
    report = {
        "split": "development",
        "splits": {"development": ["dev"]},
        "predictions": [{"id": "test"}],
    }
    with pytest.raises(ValueError, match="outside the development split"):
        sample_errors(report, 1)


@pytest.mark.parametrize("kind", ["missing", "empty", "invalid"])
def test_cli_rejects_bad_input(tmp_path, kind):
    if kind != "missing":
        (tmp_path / "qa_data.json").write_text("[]" if kind == "empty" else "invalid")
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.run_halueval",
            "--data-dir",
            str(tmp_path),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert not output.exists()
