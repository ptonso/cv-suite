import pytest
from PIL import Image

from cvsuite.prep.cli import main


@pytest.mark.parametrize("mode", ["pad", "crop", "distort"])
@pytest.mark.parametrize("backend", ["opencv", "pillow"])
def test_square_outputs_are_square(tmp_path, mode: str, backend: str) -> None:
    (tmp_path / "src").mkdir()
    Image.new("RGB", (40, 20)).save(tmp_path / "src" / "a.png")

    main(["process", str(tmp_path / "src"), str(tmp_path / "out"), "--size", "16", "--resize-mode", "square", "--square-mode", mode, "--backend", backend])

    with Image.open(tmp_path / "out" / "a.png") as image:
        assert image.size == (16, 16)


def test_square_requires_a_square_mode(tmp_path) -> None:
    with pytest.raises(SystemExit, match="square-mode"):
        main(["process", str(tmp_path), str(tmp_path / "out"), "--size", "16", "--resize-mode", "square"])
