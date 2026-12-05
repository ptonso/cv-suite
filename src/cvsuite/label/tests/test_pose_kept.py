"""Transforms keep pose annotations writable."""

from argparse import Namespace
from pathlib import Path

from PIL import Image

from cvsuite.common.core import BBox, ImageRecord, Keypoints, Record, VisionDataset
from cvsuite.common.io import write_dataset
from cvsuite.label.transform.filter.commands import apply as apply_cmd
from cvsuite.label.transform.ops.core.rebox import rebox_item


def _pose_dataset(root: Path) -> VisionDataset:
    path = root / "img.jpg"
    Image.new("RGB", (20, 20)).save(path)
    record = Record(
        image=ImageRecord(path=path, width=20, height=20),
        boxes=[BBox(cx=0.5, cy=0.5, w=0.4, h=0.4, cls=0, label="person", score=0.9, kind="pose")],
        kpts=[Keypoints(points=[(0.4, 0.4, 2), (0.6, 0.6, 2)], cls=0, label="person", kind="pose")],
    )
    return VisionDataset(records=[record], classes=["person"], root=root, task="pose")


def _pose_lines(ds: VisionDataset, dst: Path) -> list[str]:
    write_dataset(ds, dst, format="yolo", task="pose")
    return [line for path in dst.rglob("*.txt") for line in path.read_text().splitlines()]


def test_rebox_keeps_a_writable_pose_box(tmp_path: Path) -> None:
    ds = _pose_dataset(tmp_path)
    ds.records = [rebox_item(ds.records[0], mode="tight", margin=0.0, edge_tol=0.0)]

    assert [box.kind for box in ds.records[0].boxes] == ["pose"]
    assert len(_pose_lines(ds, tmp_path / "out")) == 1


def test_rebox_exports_detections_when_det_is_requested(tmp_path: Path) -> None:
    ds = _pose_dataset(tmp_path)
    ds.records = [rebox_item(ds.records[0], mode="tight", margin=0.0, edge_tol=0.0)]
    write_dataset(ds, tmp_path / "out", format="yolo", task="det")

    assert len((tmp_path / "out/train/labels/img.txt").read_text().split()) == 5
    assert (tmp_path / "out/train/labels_pose/img.txt").read_text()
    assert [box.kind for box in ds.records[0].boxes] == ["pose"]


def test_det_request_takes_one_box_from_a_record_with_both_kinds(tmp_path: Path) -> None:
    ds = _pose_dataset(tmp_path)
    ds.records[0].boxes.append(BBox(cx=0.5, cy=0.5, w=0.2, h=0.2, cls=0, label="person"))
    write_dataset(ds, tmp_path / "out", format="yolo", task="det")

    assert len((tmp_path / "out/train/labels/img.txt").read_text().splitlines()) == 1


def test_filter_apply_keeps_pose_boxes(tmp_path: Path) -> None:
    parser = __import__("argparse").ArgumentParser()
    apply_cmd.attach(parser)
    args = parser.parse_args(["--det-conf", "0.5"])

    ds = apply_cmd.run(_pose_dataset(tmp_path), Namespace(**vars(args)))

    assert len(_pose_lines(ds, tmp_path / "out")) == 1
