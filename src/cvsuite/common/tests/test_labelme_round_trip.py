"""LabelMe output is built from the current annotations; source shapes only add the fields cvsuite does not model."""

import json
from dataclasses import replace
from pathlib import Path

from PIL import Image

from cvsuite.common.io import read_dataset, write_dataset
from cvsuite.common.transforms.vocab import reindex_classes

SHAPES = [
    {"label": "person", "points": [[60, 70], [10, 20]], "group_id": None, "shape_type": "rectangle", "flags": {}, "description": "d"},
    {"label": "person-nose", "points": [[30, 30]], "group_id": None, "shape_type": "point", "flags": {}},
    {"label": "dog-tail", "points": [[90, 90]], "group_id": 4, "shape_type": "point", "flags": {}},
    {"label": "cat", "points": [[5, 5], [8, 8]], "group_id": None, "shape_type": "circle", "flags": {}},
]


def _read(root: Path):
    root.mkdir()
    Image.new("RGB", (100, 100)).save(root / "a.jpg")
    (root / "a.json").write_text(json.dumps({"imagePath": "a.jpg", "imageWidth": 100, "imageHeight": 100, "shapes": SHAPES}), encoding="utf-8")
    return read_dataset(root, format="labelme")


def _written(ds, dst: Path) -> list[tuple]:
    write_dataset(ds, dst, format="labelme")
    shapes = json.loads((dst / "a.json").read_text(encoding="utf-8"))["shapes"]
    return sorted((s["shape_type"], s["label"], s["points"], s.get("group_id"), s.get("description")) for s in shapes)


def test_round_trip_neither_duplicates_nor_loses_shapes(tmp_path: Path) -> None:
    expected = [
        ("circle", "cat", [[5, 5], [8, 8]], None, None),
        ("point", "dog-tail", [[90, 90]], 4, None),
        ("point", "person-nose", [[30, 30]], None, None),
        ("rectangle", "person", [[10, 20], [60, 70]], None, "d"),
    ]

    assert _written(_read(tmp_path / "src"), tmp_path / "out") == expected
    assert _written(read_dataset(tmp_path / "out", format="labelme"), tmp_path / "again") == expected


def test_removed_annotations_stay_removed(tmp_path: Path) -> None:
    ds = _read(tmp_path / "src")
    ds.records = [replace(ds.records[0], boxes=[], kpts=[])]

    assert [s[0] for s in _written(ds, tmp_path / "out")] == ["circle"]


def test_class_changes_reach_point_labels(tmp_path: Path) -> None:
    ds = _read(tmp_path / "src")
    new = ["human", *[c for c in ds.classes if c not in ("person", "dog")]]
    out, _ = reindex_classes(ds, {"person": "human", "dog": None}, new)

    assert [s[1] for s in _written(out, tmp_path / "out")] == ["cat", "human-nose", "human"]
