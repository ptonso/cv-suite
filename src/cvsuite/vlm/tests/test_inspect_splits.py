"""`vlm inspect --split` selects once, so a prefix such as `train` shows `train2014`."""

import argparse
from pathlib import Path

from cvsuite.common.core import ImageRecord, Record, VisionDataset
from cvsuite.vlm.core import inspect as core
from cvsuite.vlm.output.commands import inspect as command


def test_prefix_selected_records_reach_the_preview(monkeypatch, tmp_path: Path) -> None:
    dataset = VisionDataset(records=[Record(image=ImageRecord(path=tmp_path / "a.jpg", width=1, height=1), split="train2014")])
    shown = []
    monkeypatch.setattr(core, "run_preview", lambda ds, **kwargs: shown.append(([r.split for r in ds.records], kwargs)))

    command.run(dataset, argparse.Namespace(split="train", max=0))

    assert shown == [(["train2014"], {"max_items": 0})]
