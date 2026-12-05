"""Resolving a model repo into `models/<org>/<name>`: sharing, downloading and resuming."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvsuite.common.fm.core import paths, utils

REPO_FILES = ("config.json", "model.safetensors")


class _FakeHub:
    def __init__(self, files: tuple[str, ...] = REPO_FILES, sha: str = "rev-new") -> None:
        self.files = files
        self.sha = sha
        self.downloads: list[str] = []
        self.fail_after: int | None = None
        self.drop: tuple[str, ...] = ()

    def model_info(self, model_id, revision=None, token=None):
        return SimpleNamespace(sha=self.sha, siblings=[SimpleNamespace(rfilename=name) for name in self.files])

    def snapshot_download(self, *, repo_id, local_dir, revision, token, allow_patterns):
        self.downloads.append(repo_id)
        wanted = [name for name in self.files if allow_patterns is None or name in allow_patterns]
        for count, name in enumerate(name for name in wanted if name not in self.drop):
            if count == self.fail_after:
                raise ConnectionError("connection reset")
            path = Path(local_dir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(revision, encoding="utf-8")
        return local_dir


@pytest.fixture
def hub(monkeypatch) -> _FakeHub:
    fake = _FakeHub()
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=lambda: fake, snapshot_download=fake.snapshot_download),
    )
    monkeypatch.setattr(utils, "ensure_hf_token", lambda: None)
    return fake


@pytest.fixture
def home(monkeypatch, tmp_path: Path) -> Path:
    env = {"CVSUITE_HOME": str(tmp_path / "cvsuite"), "HF_HUB_CACHE": str(tmp_path / "hf")}
    monkeypatch.setattr(paths, "_ENV_AT_IMPORT", env)
    return tmp_path / "cvsuite"


def _seed_user_repo(tmp_path: Path, model_id: str, files: tuple[str, ...] = REPO_FILES) -> Path:
    repo_dir = tmp_path / "hf" / f"models--{model_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / "rev-1"
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("user", encoding="utf-8")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("rev-1", encoding="utf-8")
    return snapshot


def _resolve(home: Path, model_id: str = "facebook/sam3", **kwargs) -> utils.HFModelSource:
    return utils.materialize_hf_model_source(model_id, models_dir=home / "models", **kwargs)


def test_complete_user_snapshot_is_symlinked(hub: _FakeHub, home: Path, tmp_path: Path) -> None:
    snapshot = _seed_user_repo(tmp_path, "facebook/sam3")

    source = _resolve(home)

    link = home / "models" / "facebook" / "sam3"
    assert link.is_symlink() and link.resolve() == snapshot.resolve()
    assert source.load_arg == str(link)
    assert source.revision == "rev-1"
    assert source.local_files_only is True
    assert hub.downloads == []


def test_download_lands_as_real_files_and_is_reused(hub: _FakeHub, home: Path) -> None:
    first = _resolve(home)
    second = _resolve(home)

    target = home / "models" / "facebook" / "sam3"
    assert first == second
    assert first.snapshot_path == target
    assert first.revision == "rev-new"
    assert (target / "model.safetensors").is_file() and not (target / "model.safetensors").is_symlink()
    assert hub.downloads == ["facebook/sam3"]


@pytest.mark.parametrize("damage", ["config-only", "dangling-weight", "missing-shard"])
def test_incomplete_user_snapshot_is_not_shared(hub: _FakeHub, home: Path, tmp_path: Path, damage: str) -> None:
    snapshot = _seed_user_repo(tmp_path, "facebook/sam3", files=("config.json",))
    if damage == "dangling-weight":
        (snapshot / "model.safetensors").symlink_to(tmp_path / "gone")
    if damage == "missing-shard":
        (snapshot / "model-1.safetensors").write_text("user", encoding="utf-8")
        (snapshot / "model.safetensors.index.json").write_text(
            '{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}', encoding="utf-8"
        )

    source = _resolve(home)

    assert hub.downloads == ["facebook/sam3"]
    assert not source.snapshot_path.is_symlink()


def test_user_snapshot_missing_a_required_file_is_not_shared(hub: _FakeHub, home: Path, tmp_path: Path) -> None:
    _seed_user_repo(tmp_path, "facebook/sam3", files=("config.json",))
    hub.files = ("config.json", "sam.pt")

    source = _resolve(home, allow_patterns=["sam.pt"])

    assert hub.downloads == ["facebook/sam3"]
    assert (source.snapshot_path / "sam.pt").is_file()


def test_broken_share_is_unlinked_and_refetched(hub: _FakeHub, home: Path, tmp_path: Path) -> None:
    snapshot = _seed_user_repo(tmp_path, "facebook/sam3")
    _resolve(home)
    shutil.rmtree(snapshot)

    source = _resolve(home)

    assert hub.downloads == ["facebook/sam3"]
    assert source.snapshot_path.is_dir() and not source.snapshot_path.is_symlink()


def test_share_disabled_replaces_the_link_without_writing_through_it(
    hub: _FakeHub, home: Path, tmp_path: Path
) -> None:
    snapshot = _seed_user_repo(tmp_path, "facebook/sam3")
    _resolve(home)

    source = _resolve(home, share=False)

    assert not source.snapshot_path.is_symlink()
    assert (source.snapshot_path / "model.safetensors").read_text(encoding="utf-8") == "rev-new"
    assert (snapshot / "model.safetensors").read_text(encoding="utf-8") == "user"


def test_interrupted_download_resumes_in_place(hub: _FakeHub, home: Path) -> None:
    hub.fail_after = 1
    with pytest.raises(ConnectionError):
        _resolve(home)
    target = home / "models" / "facebook" / "sam3"
    assert (target / "config.json").is_file()
    assert paths.read_model_marker(target) is None

    hub.fail_after = None
    _resolve(home)

    assert hub.downloads == ["facebook/sam3"] * 2
    assert paths.read_model_marker(target)["full"] is True


def test_silently_partial_download_fails(hub: _FakeHub, home: Path) -> None:
    hub.drop = ("model.safetensors",)

    with pytest.raises(RuntimeError, match="incomplete; missing: model.safetensors"):
        _resolve(home)

    assert paths.read_model_marker(home / "models" / "facebook" / "sam3") is None


def test_requesting_another_revision_replaces_the_folder(hub: _FakeHub, home: Path) -> None:
    hub.files = (*REPO_FILES, "removed-upstream.txt")
    _resolve(home)
    hub.files, hub.sha = REPO_FILES, "rev-next"

    source = _resolve(home, revision="rev-next")

    assert source.revision == "rev-next"
    assert not (source.snapshot_path / "removed-upstream.txt").exists()


def test_single_file_download_does_not_pass_for_the_whole_repo(hub: _FakeHub, home: Path) -> None:
    file_path = utils.materialize_hf_file("facebook/sam3", "config.json", models_dir=home / "models")
    assert file_path.is_file()

    source = _resolve(home)

    assert hub.downloads == ["facebook/sam3"] * 2
    assert (source.snapshot_path / "model.safetensors").is_file()


def test_gated_repo_error_is_explained(hub: _FakeHub, home: Path) -> None:
    def _denied(*args, **kwargs):
        raise OSError("403 Forbidden: gated repo")

    hub.model_info = _denied

    with pytest.raises(RuntimeError, match="Access to Hugging Face model 'facebook/sam3' was denied"):
        _resolve(home)


def test_ids_without_an_org_are_left_to_the_library(hub: _FakeHub, home: Path, tmp_path: Path) -> None:
    source = _resolve(home, "local-only-name", caller_cwd=tmp_path)

    assert source.snapshot_path is None
    assert source.load_arg == "local-only-name"
    assert utils.build_hf_source_kwargs(source) == {}
