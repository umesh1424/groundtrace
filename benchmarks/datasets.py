"""Dataset adapters and deterministic QA split construction."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    id: str
    source_id: str
    question: str
    answer: str
    context: tuple[str, ...]
    hallucinated: bool
    official_split: str = ""
    pair_id: str = ""
    gold_spans: tuple[dict, ...] = ()


def text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def records(path: Path) -> Iterator[tuple[str, dict]]:
    with path.open(encoding="utf-8-sig") as file:
        first = next((line for line in file if line.strip()), "")
        file.seek(0)
        if first.lstrip().startswith("["):
            values = enumerate(json.load(file), 1)
        else:
            values = (
                (number, json.loads(line)) for number, line in enumerate(file, 1) if line.strip()
            )
        for number, row in values:
            location = f"{path}:{number}"
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected an object")
            yield location, row


def dataset_files(data_dir: Path, dataset: str) -> tuple[Path, ...]:
    names = ("qa_data.json",) if dataset == "halueval" else ("source_info.jsonl", "response.jsonl")
    for directory in (data_dir, data_dir / "data", data_dir / "dataset"):
        paths = tuple(directory / name for name in names)
        if dataset == "halueval" and not paths[0].exists():
            paths = (directory / "qa_data.jsonl",)
        if all(path.is_file() for path in paths):
            return paths
    raise FileNotFoundError(f"{data_dir}: expected {', '.join(names)}")


def load_halueval(data_dir: Path, subset: str | None = None) -> list[Example]:
    if subset not in (None, "qa"):
        raise ValueError("the HaluEval evidence benchmark only supports QA")
    (path,) = dataset_files(data_dir, "halueval")
    examples = []
    for location, row in records(path):
        try:
            question = text(row, "question" if "question" in row else "query")
            knowledge = text(row, "knowledge" if "knowledge" in row else "context")
            pair_id = f"qa-{len(examples) // 2}"
            for key, positive in (("right_answer", False), ("hallucinated_answer", True)):
                examples.append(
                    Example(
                        f"{pair_id}:{key}",
                        pair_id,
                        question,
                        text(row, key),
                        (knowledge,),
                        positive,
                        pair_id=pair_id,
                    )
                )
        except ValueError as error:
            raise ValueError(f"{location}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: no QA examples")
    return examples


def load_ragtruth(data_dir: Path, subset: str | None = None) -> list[Example]:
    if subset not in (None, "qa"):
        raise ValueError("the RAGTruth evidence benchmark only supports QA")
    source_path, response_path = dataset_files(data_dir, "ragtruth")
    sources: dict[str, tuple[str, tuple[str, ...]] | None] = {}
    for location, row in records(source_path):
        try:
            source_id = text(row, "source_id")
            if source_id in sources:
                raise ValueError(f"duplicate source_id {source_id}")
            task = text(row, "task_type").casefold()
            sources[source_id] = None
            if task == "qa":
                info = row.get("source_info")
                if not isinstance(info, dict):
                    raise ValueError("QA source_info must be an object")
                passages = text(info, "passages")
                chunks = re.split(r"(?im)(?=^[ \t]*passage[ \t]+\d+[ \t]*:)", passages)
                sources[source_id] = (
                    text(info, "question"),
                    tuple(chunk.strip() for chunk in chunks if chunk.strip()),
                )
        except ValueError as error:
            raise ValueError(f"{location}: {error}") from error

    examples = []
    seen = set()
    for location, row in records(response_path):
        try:
            source_id = text(row, "source_id")
            if source_id not in sources:
                raise ValueError(f"unknown source_id {source_id}")
            source = sources[source_id]
            if source is None:
                continue
            id_ = text(row, "id")
            if id_ in seen:
                raise ValueError(f"duplicate response id {id_}")
            seen.add(id_)
            answer = text(row, "response")
            split = text(row, "split")
            if split not in {"train", "test"}:
                raise ValueError(f"invalid split: {split}")
            spans = row.get("labels")
            if not isinstance(spans, list):
                raise ValueError("labels must be a list")
            for span in spans:
                if not isinstance(span, dict):
                    raise ValueError("each label must be an object")
                start, end = span.get("start"), span.get("end")
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= len(answer)
                ):
                    raise ValueError("label span offsets are outside the response")
                text(span, "label_type")
            examples.append(
                Example(
                    id_,
                    source_id,
                    source[0],
                    answer,
                    source[1],
                    bool(spans),
                    split,
                    gold_spans=tuple(spans),
                )
            )
        except ValueError as error:
            raise ValueError(f"{location}: {error}") from error
    if not examples:
        raise ValueError(f"{response_path}: no QA responses")
    return examples


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value))


def split_examples(
    examples: list[Example], seed: int
) -> tuple[dict[str, list[Example]], list[str]]:
    """Keep source IDs, duplicate questions and duplicate evidence blocks together."""
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for example in examples:
        keys = [
            f"source:{example.source_id}",
            f"question:{digest(normalize(example.question))}",
            f"evidence:{digest(normalize(' '.join(example.context)))}",
        ]
        for key in keys:
            parents.setdefault(key, key)
        for key in keys[1:]:
            left, right = sorted((root(keys[0]), root(key)))
            parents[right] = left

    groups: dict[str, list[Example]] = {}
    for example in examples:
        group = root(f"source:{example.source_id}")
        groups.setdefault(group, []).append(example)

    official_test = any(example.official_split == "test" for example in examples)
    splits: dict[str, list[Example]] = {"development": [], "validation": [], "test": []}
    excluded = []
    for group, members in sorted(groups.items()):
        if any(example.official_split == "test" for example in members):
            splits["test"].extend(
                example for example in members if example.official_split == "test"
            )
            excluded.extend(example.id for example in members if example.official_split != "test")
            continue
        bucket = int(digest(f"{seed}:{group}")[:8], 16) % 100
        split = "development" if bucket < 60 else "validation"
        if not official_test:
            split = "test" if bucket >= 80 else split
        splits[split].extend(members)
    return splits, excluded
