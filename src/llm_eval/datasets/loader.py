"""YAML and JSONL dataset loader with schema validation, tag filtering, and SHA-256 versioning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import yaml

from llm_eval.datasets.schemas import EvalCase, EvalDataset


def compute_dataset_fingerprint(dataset: EvalDataset) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical dataset content.

    Excludes the ``fingerprint`` field itself so hashing is idempotent.
    """
    payload: Dict[str, Any] = {
        "name": dataset.name,
        "version": dataset.version,
        "cases": [
            case.model_dump(mode="json", exclude_none=True)
            for case in sorted(dataset.cases, key=lambda c: c.id)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def filter_dataset(
    dataset: EvalDataset,
    tags: Optional[Sequence[str]] = None,
    match_all_tags: bool = False,
    limit: Optional[int] = None,
) -> EvalDataset:
    """Return a filtered copy of ``dataset`` with recalculated fingerprint."""
    cases = list(dataset.cases)
    if tags:
        wanted = {t.strip().lower() for t in tags if t and t.strip()}
        if wanted:
            if match_all_tags:
                cases = [c for c in cases if wanted.issubset(set(c.tags))]
            else:
                cases = [c for c in cases if wanted.intersection(set(c.tags))]
    if limit is not None and limit >= 0:
        cases = cases[:limit]

    filtered = dataset.model_copy(update={"cases": cases})
    filtered.fingerprint = compute_dataset_fingerprint(filtered)
    return filtered


def load_dataset(
    path: Union[str, Path],
    tags: Optional[Sequence[str]] = None,
    match_all_tags: bool = False,
    limit: Optional[int] = None,
) -> EvalDataset:
    """Load and validate an EvalDataset from a YAML (.yaml/.yml) or JSONL (.jsonl) file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"YAML dataset must be a mapping at top-level: {file_path}")
        if "name" not in raw:
            raw["name"] = file_path.stem
        dataset = EvalDataset.model_validate(raw)
    elif suffix == ".jsonl":
        cases: List[EvalCase] = []
        metadata: Dict[str, Any] = {}
        name = file_path.stem
        version = "1.0.0"
        description = ""
        for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {file_path}: {exc}") from exc
            if isinstance(obj, dict) and obj.get("_meta"):
                name = str(obj.get("name", name))
                version = str(obj.get("version", version))
                description = str(obj.get("description", description))
                metadata.update({k: v for k, v in obj.items() if k not in {"_meta", "name", "version", "description"}})
            else:
                cases.append(EvalCase.model_validate(obj))
        dataset = EvalDataset(
            name=name,
            version=version,
            description=description,
            cases=cases,
            metadata=metadata,
        )
    elif suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            dataset = EvalDataset(name=file_path.stem, cases=[EvalCase.model_validate(item) for item in raw])
        elif isinstance(raw, dict):
            raw.setdefault("name", file_path.stem)
            dataset = EvalDataset.model_validate(raw)
        else:
            raise ValueError(f"Unsupported JSON dataset structure in {file_path}")
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Expected .yaml, .yml, .jsonl, or .json.")

    dataset.fingerprint = compute_dataset_fingerprint(dataset)
    if tags or limit is not None:
        return filter_dataset(dataset, tags=tags, match_all_tags=match_all_tags, limit=limit)
    return dataset


def save_dataset_yaml(dataset: EvalDataset, path: Union[str, Path]) -> Path:
    """Persist an EvalDataset as YAML with updated fingerprint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dataset_copy = dataset.model_copy(deep=True)
    dataset_copy.fingerprint = compute_dataset_fingerprint(dataset_copy)
    data = dataset_copy.model_dump(mode="json", exclude_none=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def save_dataset_jsonl(dataset: EvalDataset, path: Union[str, Path]) -> Path:
    """Persist an EvalDataset as JSONL (with leading _meta header line)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        json.dumps(
            {
                "_meta": True,
                "name": dataset.name,
                "version": dataset.version,
                "description": dataset.description,
            },
            sort_keys=True,
        )
    ]
    for case in dataset.cases:
        lines.append(json.dumps(case.model_dump(mode="json", exclude_none=True), sort_keys=True))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
