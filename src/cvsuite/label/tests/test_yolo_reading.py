"""The YOLO reader reads every listed image and honors `kpt_shape`."""

from pathlib import Path

import pytest
import yaml
from PIL import Image

from cvsuite.common.io import read_dataset


def _item(images: Path, labels: Path, name: str, line: str = "0 0.5 0.5 0.2 0.2") -> None:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(images / f"{name}.jpg")
    (labels / f"{name}.txt").write_text(line + "\n", encoding="utf-8")


def _names(ds) -> list[tuple[str, str]]:
    return sorted((record.split, Path(record.image.path).stem) for record in ds.records)


def test_every_folder_of_a_list_valued_split_is_read(tmp_path: Path) -> None:
    for folder in ("a", "b"):
        _item(tmp_path / folder / "images", tmp_path / folder / "labels", folder)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"names": ["x"], "train": ["a/images", "b/images"]}), encoding="utf-8")

    assert _names(read_dataset(tmp_path, format="yolo")) == [("train", "a"), ("train", "b")]


@pytest.mark.parametrize("splits", [None, ["val"]])
def test_a_valid_folder_without_data_yaml_is_the_val_split(tmp_path: Path, splits) -> None:
    for folder in ("train", "valid"):
        _item(tmp_path / folder / "images", tmp_path / folder / "labels", folder)

    expected = [("train", "train"), ("val", "valid")] if splits is None else [("val", "valid")]
    assert _names(read_dataset(tmp_path, format="yolo", splits=splits)) == expected


@pytest.mark.parametrize("count", [2, 3])
def test_two_value_keypoints_follow_kpt_shape(tmp_path: Path, count: int) -> None:
    points = [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)][:count]
    line = "0 0.5 0.5 0.4 0.4 " + " ".join(f"{x} {y}" for x, y in points)
    _item(tmp_path / "train" / "images", tmp_path / "train" / "labels", "a", line)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"names": ["x"], "train": "train/images", "kpt_shape": [count, 2]}), encoding="utf-8")

    ds = read_dataset(tmp_path, format="yolo")

    assert ds.records[0].kpts[0].points == [(x, y, 2.0) for x, y in points]
