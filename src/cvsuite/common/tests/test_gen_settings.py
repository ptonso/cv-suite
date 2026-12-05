"""Generation settings: defaults, then `--config`, then flags; one seed per generated image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvsuite.common.core import FMRequest

Image = pytest.importorskip("PIL.Image")
torch = pytest.importorskip("torch")

from cvsuite.common.fm.providers.bases.diffusion import BaseGenerationBackend  # noqa: E402
from cvsuite.common.fm.providers.bases.gen import _load_generation_config  # noqa: E402


@dataclass(frozen=True)
class _Options:
    model_id: str | None = "default/model"
    width: int | None = None
    num_inference_steps: int | None = 28
    seed: int | None = None


def _backend(config: dict, meta: dict | None = None) -> BaseGenerationBackend:
    backend = object.__new__(BaseGenerationBackend)
    backend.config, backend.device = config, torch.device("cpu")
    backend.dataset = SimpleNamespace(meta=meta or {})
    return backend


def test_config_file_beats_defaults_and_flags_beat_the_file(tmp_path: Path) -> None:
    path = tmp_path / "gen.yaml"
    path.write_text("model_id: from/yaml\nnum_inference_steps: 4\nwidth: 512\n", encoding="utf-8")
    ctx = SimpleNamespace(config_path=path, options=_Options(width=768), request=FMRequest(provider="x", task="gen", model_args={"width": 768}))

    assert _load_generation_config(ctx) == {"model_id": "from/yaml", "num_inference_steps": 4, "width": 768, "seed": None}


def test_unset_size_follows_the_source_image() -> None:
    backend = _backend({"width": None, "height": None})
    image = Image.new("RGB", (640, 480))

    assert (backend.width_for(image), backend.height_for(image), backend.width_for()) == (640, 480, 1024)


def test_every_sample_of_every_prompt_gets_its_own_seed() -> None:
    backend = _backend({"seed": 7}, {"gen_num_images_per_prompt": 3})

    seeds = [backend.generator_for(SimpleNamespace(prompt_index=p, sample_index=s)).initial_seed() for p in range(2) for s in range(3)]

    assert seeds == [7, 8, 9, 10, 11, 12]
