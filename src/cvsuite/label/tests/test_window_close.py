"""Closing a preview window makes `waitKey` return -1: the preview ends there."""

from pathlib import Path

import cv2
import pytest
from PIL import Image

from cvsuite.common.core import ImageRecord, Record, VQA, VisionDataset
from cvsuite.label.core.annotate import preview
from cvsuite.vlm.core import inspect as vlm_inspect


@pytest.mark.parametrize("run", [lambda ds: preview.run_preview(ds, None, 0), vlm_inspect.run_preview])
def test_closing_the_window_ends_the_preview(monkeypatch, tmp_path: Path, run) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    ds = VisionDataset(records=[Record(image=ImageRecord(path=tmp_path / "a.jpg", width=8, height=8), vqas=[VQA("q", "a")])], root=tmp_path)
    keys = iter([-1])
    for name in ("namedWindow", "setWindowTitle", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))

    run(ds)
