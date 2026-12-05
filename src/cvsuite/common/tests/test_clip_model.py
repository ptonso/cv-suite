from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cvsuite.common.fm.providers.classify import clip

REPO_FILES = [
    "config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "model.safetensors", "pytorch_model.bin", "open_clip_model.safetensors", "open_clip_pytorch_model.bin",
]


def test_clip_fetches_one_copy_of_the_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    patterns: list[str] = []

    def materialize(model_id: str, **kwargs: object) -> None:
        patterns.extend(kwargs["allow_patterns"])
        raise LookupError

    monkeypatch.setattr(clip.utils, "materialize_hf_model_source", materialize)
    with pytest.raises(LookupError):
        clip._load_model(tmp_path, tmp_path, torch.device("cpu"), torch.float32)

    fetched = [name for name in REPO_FILES if any(fnmatch(name, pattern) for pattern in patterns)]
    assert [name for name in fetched if name.endswith((".safetensors", ".bin"))] == ["model.safetensors"]
    assert {"tokenizer.json", "vocab.json", "merges.txt"} <= set(fetched)
