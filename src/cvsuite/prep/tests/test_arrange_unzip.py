"""`arrange --unzip` reads images out of archives and leaves the archives alone."""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from cvsuite.prep.cli import main


def _png(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (shade,) * 3).save(buffer, format="PNG")
    return buffer.getvalue()


def _tar(path: Path, name: str) -> None:
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(_png(1))
        archive.addfile(info, io.BytesIO(_png(1)))


def _zip(path: Path, name: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, _png(2))


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("link_mode", ["copy", "move", "hard"])
def test_archive_images_are_arranged_and_the_archives_stay(tmp_path: Path, link_mode: str) -> None:
    src = tmp_path / "src"
    (src / "day").mkdir(parents=True)
    _zip(src / "day" / "pack.zip", "x/a.png")
    _tar(src / "more.tar.gz", "b.png")

    main(["arrange", str(src), str(tmp_path / "out"), "--unzip", "--link-mode", link_mode, "--no-manifest"])

    assert _files(tmp_path / "out") == ["day/pack/x/a.png", "more/b.png"]
    assert _files(src) == ["day/pack.zip", "more.tar.gz"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "src"]


@pytest.mark.parametrize("build", [_zip, _tar])
def test_a_member_escaping_the_archive_is_rejected(tmp_path: Path, build) -> None:
    (tmp_path / "src").mkdir()
    build(tmp_path / "src" / ("bad.zip" if build is _zip else "bad.tar.gz"), "../../escaped.png")

    with pytest.raises((SystemExit, tarfile.FilterError)):
        main(["arrange", str(tmp_path / "src"), str(tmp_path / "out"), "--unzip"])

    assert not list(tmp_path.rglob("escaped.png"))


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    _zip(tmp_path / "src" / "pack.zip", "a.png")

    main(["arrange", str(tmp_path / "src"), str(tmp_path / "deep" / "out"), "--unzip", "--dry-run"])

    assert [p.name for p in tmp_path.iterdir()] == ["src"]
