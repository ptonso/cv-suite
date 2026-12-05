"""prep never overwrites or deletes an image it has not safely written elsewhere."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from cvsuite.prep.cli import main


def _write(path: Path, level: int) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(level, level, level)).save(path)
    return path.read_bytes()


def _levels(root: Path) -> list[int]:
    return sorted(Image.open(path).convert("L").getpixel((0, 0)) for path in root.rglob("*") if path.suffix in (".jpg", ".png", ".bmp"))


@pytest.mark.parametrize("backend", ["pillow", "opencv"])
def test_process_conversion_keeps_both_images_of_one_stem(tmp_path: Path, backend: str) -> None:
    _write(tmp_path / "in" / "a.bmp", 40)
    _write(tmp_path / "in" / "a.png", 200)

    main(["process", str(tmp_path / "in"), str(tmp_path / "out"), "--to-format", "png", "--transfer", "move", "--backend", backend])

    assert sorted(path.name for path in (tmp_path / "out").glob("*.png")) == ["a.png", "a_1.png"]
    assert _levels(tmp_path / "out") == [40, 200]


@pytest.mark.parametrize("names", [("a.bmp", "a.png"), ("a.png", "a.tif")])
def test_process_in_place_conversion_never_overwrites_a_pending_source(tmp_path: Path, names: tuple[str, str]) -> None:
    for name, level in zip(names, (40, 200)):
        _write(tmp_path / name, level)

    main(["process", str(tmp_path), str(tmp_path), "--to-format", "png", "--no-manifest"])

    assert {40, 200} <= set(_levels(tmp_path))


def test_process_refuses_to_move_an_image_onto_itself(tmp_path: Path) -> None:
    before = _write(tmp_path / "a.png", 40)

    with pytest.raises(SystemExit, match="onto itself"):
        main(["process", str(tmp_path), str(tmp_path), "--transfer", "move"])

    assert (tmp_path / "a.png").read_bytes() == before


def test_arrange_flatten_move_keeps_same_named_images(tmp_path: Path) -> None:
    _write(tmp_path / "in" / "a" / "img.jpg", 40)
    _write(tmp_path / "in" / "b" / "img.jpg", 200)

    main(["arrange", str(tmp_path / "in"), str(tmp_path / "out"), "--flatten", "--link-mode", "move"])

    assert sorted(path.name for path in (tmp_path / "out").glob("*.jpg")) == ["img.jpg", "img_1.jpg"]


@pytest.mark.parametrize("command", [["arrange"], ["sample", "--frac", "1"]])
def test_flat_output_keeps_a_different_image_already_there_and_reruns_cleanly(tmp_path: Path, command: list[str]) -> None:
    _write(tmp_path / "in" / "img.jpg", 40)
    kept = _write(tmp_path / "out" / "img.jpg", 200)
    argv = [command[0], str(tmp_path / "in"), str(tmp_path / "out"), *command[1:]]

    main(argv)
    main(argv)

    assert (tmp_path / "out" / "img.jpg").read_bytes() == kept
    assert sorted(path.name for path in (tmp_path / "out").glob("*.jpg")) == ["img.jpg", "img_1.jpg"]


@pytest.mark.parametrize("link_mode", ["copy", "hard", "move"])
def test_arrange_in_place_leaves_images_where_they_are(tmp_path: Path, link_mode: str) -> None:
    before = _write(tmp_path / "img.jpg", 40)

    main(["arrange", str(tmp_path), str(tmp_path), "--link-mode", link_mode, "--no-manifest"])

    assert (tmp_path / "img.jpg").read_bytes() == before
