import pytest

from cvsuite.common.io.common import qa_from_payload
from cvsuite.vlm.core import io as vlm_io


@pytest.mark.parametrize("reader", [qa_from_payload, vlm_io.qa_from_payload])
@pytest.mark.parametrize(("answer", "expected"), [(0, "0"), (False, "False"), (None, ""), ("", "")])
def test_falsy_answers_survive(reader, answer, expected: str) -> None:
    assert reader({"question": "how many?", "answer": answer}, source="sidecar", question_keys=("question",)).answer == expected
