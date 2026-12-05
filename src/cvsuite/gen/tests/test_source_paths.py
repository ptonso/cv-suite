from pathlib import Path

from cvsuite.common.core import ImageRecord, Record, VisionDataset
from cvsuite.gen.core import expand_edit_dataset
from cvsuite.gen.output.commands.to_dst import _resolve_original_source_path


def test_originals_are_found_from_a_manifest_source(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "a.png").touch()
    dataset = VisionDataset(records=[Record(image=ImageRecord(path=Path("a.png"), width=1, height=1))], root=Path("set"))
    dataset.meta["gen_source"] = "set/data.yaml"
    monkeypatch.chdir(tmp_path)

    record = expand_edit_dataset(dataset, ["x"]).records[0]

    assert _resolve_original_source_path(dataset, record) == tmp_path / "set" / "a.png"
