"""Reads a JSON file of short texts and gives each one a stable, readable id."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
# The embedding model reads about 512 tokens and silently ignores the rest.
MAX_CHARS = 1500


@dataclass(frozen=True)
class Text:
    text_id: str
    source: str
    content: str


def read_texts(path: Path) -> list[Text]:
    """Each item needs "source" and "content". "id" is optional."""
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("The file must hold a JSON list with at least one text.")

    texts: list[Text] = []
    seen: set[str] = set()
    per_name: Counter[str] = Counter()
    for number, item in enumerate(items, start=1):
        source, content = _field(item, "source", number), _field(item, "content", number)
        if len(content) > MAX_CHARS:
            raise ValueError(
                f"Text {number} has {len(content)} characters. The limit is {MAX_CHARS}: split it."
            )
        # Counted per short name, so "a/faq.md" and "b/faq.txt" do not both get "faq#1".
        name = Path(source).stem
        per_name[name] += 1
        text_id = str(item.get("id") or f"{name}#{per_name[name]}")
        if text_id in seen:
            raise ValueError(f"Text {number}: the id {text_id!r} is used twice.")
        seen.add(text_id)
        texts.append(Text(text_id, source, content))
    return texts


def _field(item: object, name: str, number: int) -> str:
    value = item.get(name) if isinstance(item, dict) else None
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f'Text {number} needs a "{name}" that is not blank.')
    return value.strip()
