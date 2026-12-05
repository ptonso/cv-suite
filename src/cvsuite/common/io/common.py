"""Shared helpers for cvsuite IO adapters.

These utilities assume canonical `VisionDataset` and `VisionRecord` objects in
memory and handle the cross-format mechanics around YAML/JSON parsing, lazy
image metadata reads, path resolution, sample keys, and writer file copying.
"""

from __future__ import annotations

import io as bytes_io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import yaml
from PIL import Image

from cvsuite.common.core import BBox, Classification, ImageInfo, Polygon, VisionDataset, VisionRecord, VQA

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".ppm", ".tif", ".tiff", ".webp"}
DEFAULT_MANIFEST_NAMES = ("vqa.json", "manifest.json")

SAMPLE_KEY_ATTR = "vlm_sample_key"
ITEM_META_ATTR = "vlm_item_meta"
IMAGE_ID_ATTR = "vlm_image_id"
PREDOMINANT_LABEL_ATTR = "vlm_predominant_label"
CLEANUP_DIRS_META = "cleanup_dirs"
CLASS_DIR_MULTI_LABELS_ATTR = "class_dir_multi_labels"

LABELME_META_KEY = "cvsuite"
LABELME_PROMOTED_FIELDS = ("score", "prompt", "model", "text")

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_yaml_or_json(path: Path) -> Any:
    if path.suffix.lower() == ".json":
        return read_json(path)
    return read_yaml(path)


def ensure_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def polygon_instances(record: VisionRecord) -> list[list[Polygon]]:
    """Polygons grouped into instances: parts of one mask share a class and an id."""
    grouped: dict[object, list[Polygon]] = {}
    for index, poly in enumerate(record.polys):
        grouped.setdefault((poly.cls, poly.id) if poly.id is not None else index, []).append(poly)
    return list(grouped.values())


def unpaired_boxes(record: VisionRecord) -> list[BBox]:
    """Boxes that are an instance of their own: no `seg` box, and no polygon of their class shares their id or group."""
    ids = {(p.cls, p.id) for p in record.polys if p.id is not None}
    groups = {(p.cls, p.group_id) for p in record.polys if p.group_id is not None}
    return [b for b in record.boxes if b.kind != "seg" and (b.cls, b.id) not in ids and (b.cls, b.group_id) not in groups]


def canonical_task_id(task: object, *, allow_auto: bool = True) -> str | None:
    if task is None:
        return None
    raw = str(getattr(task, "value", task)).strip().lower()
    if not raw:
        return None
    if raw == "auto" and allow_auto:
        return "auto"
    aliases = {
        "cls": "cls",
        "classification": "cls",
        "multi-cls": "multi-cls",
        "multi_cls": "multi-cls",
        "multi-class": "multi-cls",
        "multiclass": "multi-cls",
        "multi-label": "multi-cls",
        "multilabel": "multi-cls",
        "det": "det",
        "detect": "det",
        "detection": "det",
        "obb": "obb",
        "inst-seg": "inst-seg",
        "inst_seg": "inst-seg",
        "seg": "inst-seg",
        "segment": "inst-seg",
        "segmentation": "inst-seg",
        "sem-seg": "sem-seg",
        "sem_seg": "sem-seg",
        "semantic-seg": "sem-seg",
        "semantic-segmentation": "sem-seg",
        "pose": "pose",
        "keypoint": "pose",
        "keypoints": "pose",
    }
    if raw not in aliases:
        raise ValueError(f"Unsupported task id: {task!r}")
    return aliases[raw]


def yolo_task_name(task: object) -> str:
    canonical = canonical_task_id(task, allow_auto=False)
    mapping = {
        "det": "det",
        "inst-seg": "seg",
        "pose": "pose",
    }
    if canonical not in mapping:
        raise ValueError(f"YOLO format does not support task {canonical!r}")
    return mapping[canonical]


def canonical_split_id(raw: object, *, default: str = "train") -> str:
    value = str(raw or default).strip().lower()
    if not value:
        return default
    aliases = {
        "train": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
        "eval": "test",
        "infer": "infer",
    }
    return aliases.get(value, value if value in {"train", "val", "test", "infer"} else default)


def image_info_from_path(path: Path) -> ImageInfo:
    return ImageInfo(path=path)


def iter_files(root: Path, *, max_depth: int = -1) -> Iterator[Path]:
    """Yield files under root. max_depth=-1 unlimited; 0 = only files directly in root.
    Depth counts directory levels below root."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if max_depth >= 0 and (len(path.relative_to(root).parts) - 1) > max_depth:
            continue
        yield path


def root_relative_path(root: Path | None, path: Path) -> Path:
    if root is None:
        return Path(path.name)
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(path.name)


def resolve_record_image_path(dataset: VisionDataset, record: VisionRecord) -> Path:
    if record.image is None:
        raise ValueError("VisionRecord.image is required")
    path = record.image.path
    if path.is_absolute():
        return path
    if dataset.root is not None:
        return dataset.root / path
    return path


def resolve_mask_path(dataset: VisionDataset, record: VisionRecord) -> Path:
    if record.semantic_mask is None:
        raise ValueError("VisionRecord.semantic_mask is required")
    path = record.semantic_mask.path
    if path.is_absolute():
        return path
    if dataset.root is not None:
        return dataset.root / path
    return path


LINK_MODES = ("copy", "hard", "sym")


def copy_or_link(src: Path, dst: Path, *, link_mode: str = "copy") -> None:
    """Place `src` at `dst` by copy, hard link or absolute symbolic link. A failure raises; no mode falls back."""
    if link_mode not in LINK_MODES:
        raise ValueError(f"Unknown link mode {link_mode!r}; expected one of {', '.join(LINK_MODES)}.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        raise FileExistsError(f"Destination already exists: {dst}")
    try:
        if link_mode == "copy":
            shutil.copy2(src, dst)
        elif link_mode == "hard":
            os.link(src, dst)
        else:
            dst.symlink_to(Path(src).resolve())
    except OSError as exc:
        raise OSError(f"Cannot {link_mode} {src} to {dst}: {exc}") from exc


def check_symlinkable(dataset: VisionDataset) -> None:
    """Raise when `--link-mode sym` would point at an image inside a temporary folder the run removes."""
    temporary = [Path(item).resolve() for item in dataset.meta.get(CLEANUP_DIRS_META, [])]
    for record in dataset.records:
        if record.image is None:
            continue
        source = resolve_record_image_path(dataset, record).resolve()
        if any(source.is_relative_to(folder) for folder in temporary):
            raise ValueError(f"--link-mode sym cannot link {source}: it lies in a temporary folder that is removed after the run. Use copy or hard.")


class OutputClaims:
    """The directories and files one writer run owns, claimed before the first write into them.

    A claimed path that already holds content raises, or with `overwrite` is removed, and only that path.
    After the claim the path holds only this run's files, so suffixing a colliding name (`stem_1`) resolves
    collisions between records of the same run. Claim leaf paths: claiming a directory after claiming one
    inside it would delete the files just written.
    """

    def __init__(self, overwrite: bool = False, source_dirs: Iterable[str | Path] = ()) -> None:
        self.overwrite = overwrite
        self._source_dirs = frozenset(os.path.realpath(item) for item in source_dirs)
        self._claimed: set[str] = set()

    @classmethod
    def for_dataset(cls, dataset: VisionDataset, overwrite: bool = False) -> "OutputClaims":
        return cls(overwrite, {resolve_record_image_path(dataset, r).parent for r in dataset.records if r.image is not None})

    def claim(self, path: Path) -> Path:
        key = os.path.realpath(path)
        if key in self._claimed or any(key.startswith(owned + os.sep) for owned in self._claimed):
            return path
        if any(owned.startswith(key + os.sep) for owned in self._claimed):
            raise RuntimeError(f"Cannot claim {path}: a path inside it was claimed earlier in this run.")
        if path.exists() and (path.is_file() or any(path.iterdir())):
            if not self.overwrite:
                raise FileExistsError(f"{path} already holds output; pass --overwrite to replace it.")
            if path.is_symlink():
                raise ValueError(f"Refusing to overwrite through the symbolic link {path}.")
            if any(item == key or item.startswith(key + os.sep) for item in self._source_dirs):
                raise ValueError(f"Refusing to overwrite {path}: it is or contains a folder of the source images.")
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        self._claimed.add(key)
        return path


def read_image_bytes(dataset: VisionDataset, record: VisionRecord, *, force_jpeg: bool = False) -> tuple[bytes, str]:
    src = resolve_record_image_path(dataset, record)
    suffix = src.suffix.lower() or ".jpg"
    if not force_jpeg and suffix in IMG_EXTS:
        return src.read_bytes(), suffix
    with Image.open(src) as image:
        rgb = image.convert("RGB")
        buffer = bytes_io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue(), ".jpg"


def sanitize_sample_key(value: str) -> str:
    cleaned = _SANITIZE_RE.sub("_", value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "sample"


def derive_sample_key_from_path(path: Path) -> str:
    no_suffix = path.with_suffix("") if path.suffix else path
    return sanitize_sample_key(no_suffix.as_posix().replace("/", "__"))


def record_relative_image_path(record: VisionRecord) -> Path:
    if record.rel_image_path is not None:
        rel = record.rel_image_path
    elif record.image is not None:
        rel = record.image.path
    else:
        rel = Path("sample")
    if rel.is_absolute():
        return Path(rel.name)
    return rel


def record_sample_key(record: VisionRecord) -> str:
    raw = record.attributes.get(SAMPLE_KEY_ATTR)
    if isinstance(raw, str) and raw.strip():
        return sanitize_sample_key(raw)
    rel = record.rel_image_path
    if isinstance(rel, Path):
        return derive_sample_key_from_path(rel)
    if record.image is None:
        return "sample"
    return derive_sample_key_from_path(record.image.path)


def unique_sample_keys(records: Sequence[VisionRecord]) -> list[str]:
    used: dict[str, int] = {}
    out: list[str] = []
    for record in records:
        base = record_sample_key(record)
        idx = used.get(base, 0)
        key = base if idx == 0 else f"{base}_{idx}"
        while key in used:
            idx += 1
            key = f"{base}_{idx}"
        used[base] = idx + 1
        used[key] = 1
        out.append(key)
    return out


def record_item_meta(record: VisionRecord) -> dict[str, Any]:
    raw = record.attributes.get(ITEM_META_ATTR)
    return dict(raw) if isinstance(raw, dict) else {}


def promoted_item_fields(record: VisionRecord) -> dict[str, Any]:
    item_meta = record_item_meta(record)
    out: dict[str, Any] = {}

    image_id = record.attributes.get(IMAGE_ID_ATTR)
    if image_id is None and "image_id" in item_meta:
        image_id = item_meta["image_id"]
    if image_id is not None:
        out["image_id"] = image_id

    predominant_label = record.attributes.get(PREDOMINANT_LABEL_ATTR)
    if predominant_label is None and "predominant_label" in item_meta:
        predominant_label = item_meta["predominant_label"]
    if predominant_label is not None:
        out["predominant_label"] = predominant_label

    original_filename = item_meta.get("original_filename")
    if original_filename is None and record.rel_image_path is not None:
        original_filename = record.rel_image_path.name
    if original_filename is not None:
        out["original_filename"] = original_filename
    return out


def qa_from_payload(payload: dict[str, Any], *, source: str, question_keys: Sequence[str]) -> VQA:
    question = ""
    for key in question_keys:
        raw_question = payload.get(key)
        if raw_question is not None:
            question = str(raw_question).strip()
            if question:
                break
    if not question:
        raise ValueError("Question payload is missing a question/prompt string.")

    meta: dict[str, Any] = {}
    if payload.get("id") is not None:
        meta["id"] = payload["id"]
    if payload.get("question_id") is not None and "id" not in meta:
        meta["id"] = payload["question_id"]
    if payload.get("label") is not None:
        meta["label"] = payload["label"]
    if payload.get("ground_truth") is not None:
        meta["ground_truth"] = payload["ground_truth"]
    if payload.get("answers") is not None:
        meta["expected_answers"] = payload["answers"]

    extra_meta = payload.get("meta")
    extra = dict(extra_meta) if isinstance(extra_meta, dict) else {}
    source_value = payload.get("source")
    if source_value is None:
        source_value = extra.pop("source", source)
    meta["source"] = str(source_value) if source_value is not None else source
    if extra:
        meta["source_meta"] = extra

    return VQA(
        question=question,
        answer="" if payload.get("answer") is None else str(payload["answer"]),
        score=payload.get("score"),
        model=(str(payload["model"]) if payload.get("model") else None),
        meta=meta,
    )


def qa_to_payload(qa: VQA, *, question_key: str, id_key: str = "id") -> dict[str, Any]:
    payload: dict[str, Any] = {question_key: qa.question}
    meta = dict(qa.meta or {})

    qa_id = meta.pop("id", None)
    if qa_id is not None:
        payload[id_key] = qa_id
    label = meta.pop("label", None)
    if label is not None:
        payload["label"] = label
    ground_truth = meta.pop("ground_truth", None)
    if ground_truth is not None:
        payload["ground_truth"] = ground_truth
    expected_answers = meta.pop("expected_answers", None)
    if expected_answers is not None:
        payload["answers"] = expected_answers
    source = meta.pop("source", None)
    source_meta = meta.pop("source_meta", None)

    if qa.answer:
        payload["answer"] = qa.answer
    if qa.score is not None:
        payload["score"] = qa.score
    if qa.model:
        payload["model"] = qa.model

    merged_meta: dict[str, Any] = {}
    if isinstance(source_meta, dict):
        merged_meta.update(source_meta)
    merged_meta.update(meta)
    if source is not None:
        merged_meta["source"] = source
    if merged_meta:
        payload["meta"] = merged_meta
    return payload


def ensure_has_vqas(dataset: VisionDataset, *, allow_empty: bool = False) -> None:
    if allow_empty and not dataset.records:
        return
    if any(record.vqas for record in dataset.records):
        return
    raise ValueError("This output requires at least one question-answer entry in the dataset.")


def classification_scores(info: Classification | None) -> dict[str, float]:
    if info is None or not isinstance(info.probs, dict):
        return {}
    out: dict[str, float] = {}
    for label, score in info.probs.items():
        text = str(label).strip()
        if not text:
            continue
        try:
            out[text] = float(score)
        except (TypeError, ValueError):
            continue
    return out


def build_in_temp_root(prefix: str, build: Callable[[Path], VisionDataset]) -> VisionDataset:
    """Run `build(root)` in a fresh temporary folder that the returned dataset lists in `meta["cleanup_dirs"]`.

    The folder is removed at once when `build` raises.
    """
    root = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        dataset = build(root)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    dataset.meta = {**dataset.meta, CLEANUP_DIRS_META: [*dataset.meta.get(CLEANUP_DIRS_META, []), str(root)]}
    return dataset


def remove_dirs(paths: Iterable[str | Path]) -> None:
    for item in paths:
        if item:
            shutil.rmtree(Path(str(item)), ignore_errors=True)


def cleanup_dataset_resources(dataset: VisionDataset | None) -> None:
    if dataset is None:
        return
    raw = dataset.meta.get(CLEANUP_DIRS_META, [])
    if isinstance(raw, list):
        remove_dirs(raw)
