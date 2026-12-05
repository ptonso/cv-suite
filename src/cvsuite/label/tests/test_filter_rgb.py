from pathlib import Path

import numpy as np
from PIL import Image

from cvsuite.common.core import ImageRecord, Record, VisionDataset
from cvsuite.label.transform.filter.core import load_rgb_for_rec
from cvsuite.label.transform.filter.core.features import _color_masks, _rgb_to_hsv01


def test_rgb_is_loaded_from_the_dataset_root(tmp_path: Path) -> None:
    Image.new("RGB", (4, 4), (0, 255, 0)).save(tmp_path / "a.png")
    record = Record(image=ImageRecord(path=Path("a.png"), width=4, height=4))

    rgb = load_rgb_for_rec(VisionDataset(records=[record], root=tmp_path), record)

    assert tuple(rgb[0, 0]) == (0, 255, 0)


def test_only_red_hues_count_as_red() -> None:
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 20]]], dtype=np.uint8)

    assert _color_masks(*_rgb_to_hsv01(pixels))["red"].tolist() == [[True, False, False, True]]
