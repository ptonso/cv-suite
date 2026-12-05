from pathlib import Path

import pytest

from cvsuite.common.fm.providers.base import BaseFMModel


class _Model(BaseFMModel):
    model_name = "fake"


@pytest.mark.parametrize("name", ["labels.yaml", "labels.yml", "labels.json", "LABELS.YML"])
def test_prompt_files_are_read_by_every_suffix(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_text('["car", "person"]', encoding="utf-8")

    assert _Model().resolve_prompt(name, tmp_path) == '["car", "person"]'
