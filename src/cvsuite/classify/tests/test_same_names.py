"""Same-named files in class folders are one multi-label image when they are copies, and separate images when they differ."""

from pathlib import Path

import pytest
from PIL import Image

from cvsuite.common.io import read_dataset


def _image(path: Path, shade: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (shade,) * 3).save(path)


def _tree(root: Path, shades: dict[str, int]) -> Path:
    for name, shade in shades.items():
        _image(root / name, shade)
    return root


def test_different_images_sharing_names_are_single_label(tmp_path: Path) -> None:
    ds = read_dataset(_tree(tmp_path, {"cat/0001.png": 10, "dog/0001.png": 200}), format="class-dir")

    assert sorted(r.classification.label for r in ds.records) == ["cat", "dog"]


def test_copies_are_one_multi_label_image(tmp_path: Path) -> None:
    ds = read_dataset(_tree(tmp_path, {"cat/a.png": 10, "dog/a.png": 10}), format="class-dir")

    assert len(ds.records) == 1 and ds.task == "multi-cls"


def test_a_mix_of_copies_and_different_images_raises(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"cat/a.png": 10, "dog/a.png": 10, "cat/b.png": 30, "dog/b.png": 40})

    with pytest.raises(ValueError, match="a.png.*b.png"):
        read_dataset(root, format="class-dir")
