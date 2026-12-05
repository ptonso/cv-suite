from __future__ import annotations

from pathlib import Path

from cvsuite.common.fm.core import paths


def seed_model_dir(models_dir: Path, model_id: str, revision: str = "test-revision") -> Path:
    """A finished download, so a provider under test resolves it without the network."""

    target = paths.model_dir(models_dir, model_id)
    target.mkdir(parents=True, exist_ok=True)
    paths.write_model_marker(target, revision=revision, requested=None, full=True)
    return target
