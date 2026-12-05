from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

from cvsuite.prep.core.orient.core import _save_with_metadata


def test_a_rotated_jpeg_keeps_the_source_tables_and_subsampling(tmp_path: Path) -> None:
    pixels = np.random.default_rng(0).integers(0, 255, (32, 48, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.jpg", quality=97, subsampling=0)

    with Image.open(tmp_path / "a.jpg") as source:
        _save_with_metadata(tmp_path / "a.jpg", source, source.rotate(90, expand=True), tmp_path / "b.jpg")
        with Image.open(tmp_path / "b.jpg") as written:
            assert written.size == (32, 48)
            assert written.quantization == source.quantization
            assert JpegImagePlugin.get_sampling(written) == 0
