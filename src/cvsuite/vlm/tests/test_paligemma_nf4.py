from pathlib import Path
from types import SimpleNamespace

import pytest

from cvsuite.common.core import FMRequest, VisionDataset

pytest.importorskip("torch")
pytest.importorskip("transformers")


class _Loaded(Exception):
    pass


def test_nf4_loading_passes_one_quantization_config(monkeypatch, tmp_path: Path) -> None:
    from cvsuite.common.fm.providers.vlm import paligemma

    captured = {}
    model = paligemma.PaliGemmaModel()
    source = paligemma.utils.HFModelSource("google/x", None, False)
    monkeypatch.setattr(paligemma.utils, "materialize_hf_model_source", lambda *a, **k: source)
    monkeypatch.setattr(paligemma.utils, "select_device", lambda pref: "cpu")
    monkeypatch.setattr(model, "resolve_runtime_precision", lambda *a: SimpleNamespace(compute_dtype="fp"))
    monkeypatch.setattr(model, "build_hf_load_kwargs", lambda *a, **k: ({"quantization_config": "nf4"}, None))

    def _load(factory, precision, load_arg, **kwargs):
        captured.update(kwargs)
        raise _Loaded

    monkeypatch.setattr(model, "load_hf_pretrained_model", _load)
    ctx = SimpleNamespace(config_path=None, options=paligemma.PGOptions(), models_dir=tmp_path, caller_cwd=tmp_path, request=FMRequest(provider="paligemma", task="vlm", precision="nf4"))

    with pytest.raises(_Loaded):
        model.load_runtime(VisionDataset(records=[]), ctx)

    assert captured["quantization_config"] == "nf4"
