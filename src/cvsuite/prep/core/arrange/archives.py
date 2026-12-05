import tarfile
import zipfile
from pathlib import Path

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def archive_stem(path: Path) -> str | None:
    """The name without its archive suffix, or None for a file that is not a supported archive."""
    return next((path.name[: -len(s)] for s in ARCHIVE_SUFFIXES if path.name.lower().endswith(s)), None)


def extract_archive(archive: Path, target: Path) -> None:
    """Unpack `archive` into `target`, refusing any member that would land outside it."""
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            for name in handle.namelist():
                if not (target / name).resolve().is_relative_to(target.resolve()):
                    raise SystemExit(f"{archive} holds a member that escapes the archive: {name}")
            handle.extractall(target)
        return
    with tarfile.open(archive) as handle:
        handle.extractall(target, filter="data")
