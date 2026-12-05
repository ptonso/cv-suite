from pathlib import Path

from PIL import Image

from cvsuite.common.core import BBox, ImageRecord, Record, VisionDataset
from cvsuite.label.output.commands import to_results


def test_records_of_one_stem_keep_separate_outputs(tmp_path: Path) -> None:
    records = []
    for split in ("train", "val"):
        path = tmp_path / split / "a.jpg"
        path.parent.mkdir()
        Image.new("RGB", (16, 16)).save(path)
        records.append(Record(image=ImageRecord(path=path, width=16, height=16), split=split, boxes=[BBox(0.5, 0.5, 0.5, 0.5, 0, "x")]))
    import argparse

    parser = argparse.ArgumentParser()
    to_results.attach(parser)

    to_results.run(VisionDataset(records=records, classes=["x"], root=tmp_path), parser.parse_args([str(tmp_path / "out")]))

    assert len(list((tmp_path / "out" / "annotated").glob("*.jpg"))) == 2
    assert len(list((tmp_path / "out" / "cropped" / "x").glob("*.jpg"))) == 2
