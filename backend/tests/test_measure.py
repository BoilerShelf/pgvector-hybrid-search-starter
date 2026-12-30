import json

from app.measure import measure, table
from tests.conftest import URL
from tests.fakes import FakeEmbedder


async def test_counts_each_search_on_its_own(tmp_path):
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps([{"source": "a.txt", "content": "blue whale"}]))
    questions = tmp_path / "questions.json"
    case = {"group": "g", "question": "whale", "expected_text": "blue"}
    questions.write_text(json.dumps([case]))

    counts = await measure(URL, FakeEmbedder(), texts, questions)

    assert counts == {"g": [1, 1, 1, 1, 1]}
    assert "This kit" in table(counts, 1)
