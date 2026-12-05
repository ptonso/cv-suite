"""A negative window is never clipped to fit its image."""

from pathlib import Path

from cvsuite.common.core import BBox, ImageRecord, Record, VisionDataset
from cvsuite.label.transform.ops.core.negatives import plan_crops


def _dataset(boxes: list[BBox]) -> VisionDataset:
    record = Record(image=ImageRecord(path=Path("a.png"), width=20, height=20), boxes=boxes)
    return VisionDataset(records=[record], classes=["x"], root=Path("."))


def test_an_image_smaller_than_the_window_yields_none() -> None:
    crops, shortfalls = plan_crops(_dataset([]), imgsz=64, per_image=1, ratio=None, size_from="fixed", seed=0)

    assert crops == [] and shortfalls == [("a.png", 1, 0)]


def test_a_box_size_too_large_for_the_image_does_not_end_the_search() -> None:
    dataset = _dataset([BBox(0.3, 0.5, 0.6, 0.1, 0), BBox(0.9, 0.5, 0.05, 0.25, 0)])
    dataset.records[0].image.width = 100

    crops, shortfalls = plan_crops(dataset, imgsz=0, per_image=8, ratio=None, size_from="boxes", seed=0)

    assert len(crops) == 8 and shortfalls == []
