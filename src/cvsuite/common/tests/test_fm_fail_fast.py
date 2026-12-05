"""A record a provider cannot process stops the run, so a rerun picks it up again."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvsuite.common.core import FMRequest, ImageRecord, Record, VisionDataset

PROVIDERS = [
    ("ground.gdino", "GDINOModel"),
    ("ground.gsam", "GSAMModel"),
    ("ground.sam3", "Sam3Model"),
    ("ground.llmdet", "LLMDetModel"),
    ("ground.locate_anything", "LocateAnythingModel"),
    ("ground.rex_omni", "RexOmniModel"),
    ("ocr.paddleocr", "PaddleOCRModel"),
    ("classify.clip", "ClipModel"),
    ("vlm.blip", "BlipModel"),
]


@pytest.mark.parametrize(("module", "name"), PROVIDERS)
def test_an_unreadable_image_raises(module: str, name: str, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model = getattr(importlib.import_module(f"cvsuite.common.fm.providers.{module}"), name)()
    path = tmp_path / "gone.jpg"
    dataset = VisionDataset(
        records=[Record(image=ImageRecord(path=path, width=8, height=8))],
        classes=["text"],
        fm_request=FMRequest(provider=model.model_name, task="test"),
    )
    job = SimpleNamespace(record_idx=0, image_path=path, question="q")

    with pytest.raises(FileNotFoundError):
        model.process_batch(dataset, [job], None, None)
