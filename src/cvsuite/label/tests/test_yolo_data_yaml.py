"""The helper `data.yaml` never replaces the source's own, describes pose exports and reads back once."""

from pathlib import Path

import pytest
import yaml
from PIL import Image

from cvsuite.common.core import BBox, ImageRecord, Keypoints, Polygon, Record, VisionDataset
from cvsuite.common.io import read_dataset
from cvsuite.label import cli
from cvsuite.label.output.commands import to_yolo


def _source(root: Path) -> Path:
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "images" / "train" / "a.jpg")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text("train: images/train\nnames: [x]\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("output", ["to-yolo", "to-coco"])
@pytest.mark.parametrize("given", [".", "data.yaml"])
def test_the_source_data_yaml_is_never_replaced(tmp_path: Path, output: str, given: str) -> None:
    root = _source(tmp_path / "ds")
    before = (root / "data.yaml").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="describes the source"):
        cli.main([str(root / given), output, str(root), "--overwrite"])

    assert (root / "data.yaml").read_text(encoding="utf-8") == before
    assert not (root / "train").exists()


def test_the_source_data_yaml_is_protected_in_a_merge(tmp_path: Path) -> None:
    first, second = _source(tmp_path / "a"), _source(tmp_path / "b")

    with pytest.raises(ValueError, match="describes the source"):
        cli.main([str(first), str(second), "to-yolo", str(second)])


def test_a_rerun_into_the_same_destination_rewrites_its_data_yaml(tmp_path: Path) -> None:
    root = _source(tmp_path / "ds")

    for _ in range(2):
        assert cli.main([str(root), "to-yolo", str(tmp_path / "out"), "--overwrite"]) == 0


def _pose(tmp_path: Path, *counts: int, polys: bool = False, task: str = "pose") -> VisionDataset:
    records = []
    for index, count in enumerate(counts):
        path = tmp_path / f"{index}.jpg"
        Image.new("RGB", (8, 8)).save(path)
        records.append(
            Record(
                image=ImageRecord(path=path, width=8, height=8),
                boxes=[BBox(cx=0.5, cy=0.5, w=0.2, h=0.2, cls=0, kind="pose")],
                kpts=[Keypoints(points=[(0.5, 0.5, 2.0)] * count, cls=0, kind="pose")],
                polys=[Polygon(points=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)], cls=0)] if polys else [],
            )
        )
    return VisionDataset(records=records, classes=["x"], task=task)


def _export(dataset: VisionDataset, dst: Path) -> dict:
    to_yolo.run(dataset, _args(dst))
    return yaml.safe_load((dst / "data.yaml").read_text(encoding="utf-8"))


def _args(dst: Path):
    import argparse

    parser = argparse.ArgumentParser()
    to_yolo.attach(parser)
    return parser.parse_args([str(dst)])


def test_a_pose_export_states_its_keypoint_shape(tmp_path: Path) -> None:
    data = _export(_pose(tmp_path, 4, 4), tmp_path / "out")

    assert data["task"] == "pose" and data["kpt_shape"] == [4, 3]


def test_differing_keypoint_counts_fail_before_writing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"one keypoint count.*\[2, 4\]"):
        to_yolo.run(_pose(tmp_path, 2, 4), _args(tmp_path / "out"))

    assert not (tmp_path / "out").exists()


def test_data_yaml_names_the_task_of_the_plain_labels(tmp_path: Path) -> None:
    data = _export(_pose(tmp_path, 2, 4, polys=True, task="inst-seg"), tmp_path / "out")

    assert data["task"] == "seg" and "kpt_shape" not in data


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_a_single_split_export_reads_back_once(tmp_path: Path, split: str) -> None:
    dataset = _pose(tmp_path, 2)
    dataset.records[0].split = split
    _export(dataset, tmp_path / "out")

    assert [record.split for record in read_dataset(tmp_path / "out", format="yolo").records] == [split]
