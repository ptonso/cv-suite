from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from cvsuite.common.core.enums import Task
from cvsuite.common.core import FMRequest, ImageRecord, Record
from cvsuite.common.core import VisionDataset
from cvsuite.common.fm.providers.ocr.paddleocr import (
    _iter_ocr_entries,
    PaddleOCRJob,
    PaddleOCRModel,
    PaddleOCRRuntime,
    _load_engine_kwargs,
)


def _write_image(path: Path) -> None:
    Image.new("RGB", (20, 10), color=(255, 255, 255)).save(path)


class _FakeEngine:
    def predict(self, image_path: str):
        return [
            [
                [
                    [[1.0, 1.0], [9.0, 1.0], [9.0, 5.0], [1.0, 5.0]],
                    ("HELLO", 0.91),
                ]
            ]
        ]


def test_paddleocr_process_batch_writes_ocr_boxes(tmp_path: Path) -> None:
    image_path = tmp_path / "ocr.jpg"
    _write_image(image_path)

    dataset = VisionDataset(
        records=[Record(image=ImageRecord(path=image_path, width=20, height=10))],
        fm_request=FMRequest(provider="paddleocr", task="ocr"),
        root=tmp_path,
    )

    runtime = PaddleOCRRuntime(engine=_FakeEngine(), use_gpu=False)
    result = PaddleOCRModel().process_batch(
        dataset,
        [PaddleOCRJob(record_idx=0, image_path=image_path)],
        runtime,
        None,
    )

    rec = dataset.records[0]
    assert result.modified_record_indices == [0]
    assert dataset.task == Task.det
    assert dataset.classes == ["text"]
    assert rec.task == Task.det
    assert rec.boxes[0].kind == "ocr"
    assert rec.boxes[0].label == "text"
    assert rec.boxes[0].text == "HELLO"
    assert rec.boxes[0].score == 0.91
    assert rec.boxes[0].model == "paddleocr"


def test_load_engine_kwargs_reads_yaml_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "ocr.yaml"
    config_path.write_text("lang: en\nocr_version: PP-OCRv5\n", encoding="utf-8")

    assert _load_engine_kwargs(config_path) == {
        "lang": "en",
        "ocr_version": "PP-OCRv5",
    }


def test_load_engine_kwargs_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "ocr.yaml"
    config_path.write_text("- en\n", encoding="utf-8")

    with pytest.raises(ValueError, match="top-level mapping"):
        _load_engine_kwargs(config_path)


def test_ocr_texts_stay_with_their_boxes_when_low_scores_are_filtered() -> None:
    low, kept = [[0, 0], [1, 0], [1, 1], [0, 1]], [[5, 5], [9, 5], [9, 9], [5, 9]]
    result = {"dt_polys": [low, kept], "rec_polys": [kept], "rec_texts": ["exit"], "rec_scores": [0.9]}

    assert list(_iter_ocr_entries(result)) == [([(5.0, 5.0), (9.0, 5.0), (9.0, 9.0), (5.0, 9.0)], "exit", 0.9)]
    assert list(_iter_ocr_entries({"dt_polys": [low], "rec_polys": [], "rec_texts": [], "rec_scores": []})) == []
