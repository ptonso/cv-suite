from __future__ import annotations

from pathlib import Path

import pytest

from cvsuite.common.fm.core import paths


def _snapshot(monkeypatch, **env: str) -> None:
    monkeypatch.setattr(paths, "_ENV_AT_IMPORT", dict(env))


def _seed_repo(hub: Path, repo: str, revision: str = "abc123", files: tuple[str, ...] = ("config.json",)) -> Path:
    repo_dir = hub / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("{}", encoding="utf-8")
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text(revision, encoding="utf-8")
    return repo_dir


def test_cvsuite_home_precedence(monkeypatch, tmp_path: Path) -> None:
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "explicit"), XDG_CACHE_HOME=str(tmp_path / "xdg"))
    assert paths.cvsuite_home() == tmp_path / "explicit"

    _snapshot(monkeypatch, XDG_CACHE_HOME=str(tmp_path / "xdg"))
    assert paths.cvsuite_home() == tmp_path / "xdg" / "cvsuite"

    _snapshot(monkeypatch)
    assert paths.cvsuite_home() == Path.home() / ".cache" / "cvsuite"


def test_derived_roots_follow_home(monkeypatch, tmp_path: Path) -> None:
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"))
    assert paths.hub_dir() == tmp_path / "home" / "hub"
    assert paths.models_dir() == tmp_path / "home" / "models"
    assert paths.providers_dir() == tmp_path / "home" / "providers"

    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), CVSUITE_HUB_DIR=str(tmp_path / "bigdisk"))
    assert paths.hub_dir() == tmp_path / "bigdisk"

    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), CVSUITE_MODELS_DIR=str(tmp_path / "bigdisk"))
    assert paths.models_dir() == tmp_path / "bigdisk"
    assert paths.model_dir(paths.models_dir(), "facebook/sam3") == tmp_path / "bigdisk" / "facebook" / "sam3"


def test_user_hf_hub_precedence(monkeypatch, tmp_path: Path) -> None:
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(tmp_path / "explicit"))
    assert paths.user_hf_hub_dir() == tmp_path / "explicit"

    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HOME=str(tmp_path / "hfhome"))
    assert paths.user_hf_hub_dir() == tmp_path / "hfhome" / "hub"

    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"))
    assert paths.user_hf_hub_dir() == Path.home() / ".cache" / "huggingface" / "hub"


def test_user_hf_hub_is_none_when_it_is_our_own_hub(monkeypatch, tmp_path: Path) -> None:
    """cvsuite's own hub is not a cache of the user's to share from."""

    home = tmp_path / "home"
    (home / "hub").mkdir(parents=True)
    _snapshot(monkeypatch, CVSUITE_HOME=str(home), HF_HUB_CACHE=str(home / "hub"))
    assert paths.user_hf_hub_dir() is None


def test_runner_hands_over_the_user_hub(monkeypatch, tmp_path: Path) -> None:
    """Inside a provider HF_HUB_CACHE is cvsuite's hub; the user's arrives in FM_USER_HF_HUB."""

    home = tmp_path / "home"
    _snapshot(monkeypatch, CVSUITE_HOME=str(home), HF_HUB_CACHE=str(home / "hub"), FM_USER_HF_HUB=str(tmp_path / "hf"))
    assert paths.user_hf_hub_dir() == tmp_path / "hf"


def test_env_snapshot_survives_later_environment_mutation(monkeypatch, tmp_path: Path) -> None:
    """Libraries and providers may rewrite these at runtime; resolution must not follow."""

    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(tmp_path / "real-hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "stage" / "hub"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "stage" / "xdg"))

    assert paths.user_hf_hub_dir() == tmp_path / "real-hf"
    assert paths.cvsuite_home() == tmp_path / "home"


def test_shared_snapshot_accepts_a_complete_snapshot(monkeypatch, tmp_path: Path) -> None:
    hf_hub = tmp_path / "hf"
    repo_dir = _seed_repo(hf_hub, "facebook/sam3", files=("config.json", "model.safetensors"))
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(hf_hub))

    assert paths.shared_snapshot("facebook/sam3") == repo_dir / "snapshots" / "abc123"


def test_shared_snapshot_rejects_dangling_ref(monkeypatch, tmp_path: Path) -> None:
    """A ref pointing at a snapshot that was never completed must not be shared."""

    hf_hub = tmp_path / "hf"
    repo_dir = hf_hub / "models--facebook--sam3"
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc123", encoding="utf-8")
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(hf_hub))

    assert paths.shared_snapshot("facebook/sam3") is None


def test_shared_snapshot_rejects_wrong_revision(monkeypatch, tmp_path: Path) -> None:
    hf_hub = tmp_path / "hf"
    _seed_repo(hf_hub, "facebook/sam3", files=("model.safetensors",))
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(hf_hub))

    assert paths.shared_snapshot("facebook/sam3", "deadbeef") is None


def test_shared_snapshot_required_patterns_replace_the_weight_check(monkeypatch, tmp_path: Path) -> None:
    hf_hub = tmp_path / "hf"
    _seed_repo(hf_hub, "facebook/sam2.1-hiera-small")
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(hf_hub))

    assert paths.shared_snapshot("facebook/sam2.1-hiera-small") is None
    assert paths.shared_snapshot("facebook/sam2.1-hiera-small", require_patterns=["config.json"]) is not None
    assert paths.shared_snapshot("facebook/sam2.1-hiera-small", require_patterns=["model.safetensors"]) is None


def test_shared_snapshot_none_when_hf_cache_absent(monkeypatch, tmp_path: Path) -> None:
    _snapshot(monkeypatch, CVSUITE_HOME=str(tmp_path / "home"), HF_HUB_CACHE=str(tmp_path / "nope"))
    assert paths.shared_snapshot("facebook/sam3") is None


@pytest.mark.parametrize("model_id", ["facebook/sam3", "laion/CLIP-ViT-H-14"])
def test_hf_repo_cache_dir_matches_hub_layout(tmp_path: Path, model_id: str) -> None:
    expected = tmp_path / f"models--{model_id.replace('/', '--')}"
    assert paths.hf_repo_cache_dir(tmp_path, model_id) == expected
