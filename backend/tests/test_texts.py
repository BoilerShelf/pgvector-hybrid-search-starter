import json

import pytest

from app.services.texts import MAX_CHARS, read_texts


def _file(tmp_path, data):
    path = tmp_path / "texts.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_ids_are_readable_and_stable(tmp_path):
    items = [
        {"source": "returns.txt", "content": "a"},
        {"source": "returns.txt", "content": "b"},
        {"source": "faq.md", "content": "c", "id": "my-id"},
    ]

    texts = read_texts(_file(tmp_path, items))

    assert [t.text_id for t in texts] == ["returns#1", "returns#2", "my-id"]


def test_sources_with_the_same_short_name(tmp_path):
    items = [{"source": s, "content": "x"} for s in ("a/faq.md", "b/faq.md", "faq.txt")]

    texts = read_texts(_file(tmp_path, items))

    assert [t.text_id for t in texts] == ["faq#1", "faq#2", "faq#3"]


@pytest.mark.parametrize(
    "data",
    [
        {},
        [],
        ["text"],
        [{"source": "a.txt"}],
        [{"source": "a.txt", "content": "  "}],
        [{"source": "a.txt", "content": "x" * (MAX_CHARS + 1)}],
        [{"source": "a", "content": "x", "id": "1"}, {"source": "a", "content": "y", "id": "1"}],
    ],
)
def test_bad_files_are_refused(tmp_path, data):
    with pytest.raises(ValueError):
        read_texts(_file(tmp_path, data))
