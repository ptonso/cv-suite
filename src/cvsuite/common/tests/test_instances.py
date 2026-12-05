"""A polygon and the box sharing its id or group are one instance, in COCO output and in counts."""

import json
from pathlib import Path

import pytest
from PIL import Image

from cvsuite.common.core import BBox, ImageInfo, Keypoints, Polygon, VisionDataset, VisionRecord
from cvsuite.common.io import write_dataset
from cvsuite.common.transforms.split import _annotation_sizes, record_labels

PART = [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]
OTHER_PART = [(0.5, 0.5), (0.6, 0.5), (0.6, 0.6)]


def _record(root: Path, **kwargs) -> VisionRecord:
    Image.new("RGB", (100, 100)).save(root / "a.jpg")
    return VisionRecord(image=ImageInfo(path=root / "a.jpg", width=100, height=100), **kwargs)


def _mixed(root: Path) -> VisionDataset:
    boxes = [BBox(0.35, 0.35, 0.5, 0.5, 0, "dog", id=7), BBox(0.8, 0.8, 0.2, 0.2, 0, "dog", id=8)]
    polys = [Polygon(PART, 0, "dog", id=7), Polygon(OTHER_PART, 0, "dog", id=7)]
    return VisionDataset(records=[_record(root, boxes=boxes, polys=polys)], classes=["dog"], root=root)


def test_instances_are_counted_once(tmp_path: Path) -> None:
    record = _mixed(tmp_path).records[0]

    assert record_labels(record, ["dog"]) == ["dog", "dog"]
    assert len(_annotation_sizes(record, ["dog"])) == 2


def test_coco_keeps_box_only_annotations_and_multi_part_masks(tmp_path: Path) -> None:
    write_dataset(_mixed(tmp_path), tmp_path / "out", format="coco")

    anns = json.loads((tmp_path / "out" / "train" / "_annotations.coco.json").read_text())["annotations"]
    assert [len(ann.get("segmentation", [])) for ann in anns] == [2, 0]
    assert anns[0]["bbox"] == pytest.approx([10, 10, 50, 50])


def test_coco_refuses_to_drop_keypoints(tmp_path: Path) -> None:
    record = _record(tmp_path, kpts=[Keypoints(points=[(0.4, 0.4, 2)], cls=0)])

    with pytest.raises(ValueError, match="keypoints"):
        write_dataset(VisionDataset(records=[record], classes=["a"], root=tmp_path), tmp_path / "out", format="coco")
