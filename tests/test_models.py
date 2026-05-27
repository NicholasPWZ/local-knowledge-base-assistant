from pathlib import Path

from app.core.models import Chunk, Document


def test_document_fields():
    doc = Document(source=Path("data/docs/guide.md"), content="Hello world")
    assert doc.source == Path("data/docs/guide.md")
    assert doc.content == "Hello world"
    assert doc.metadata == {}


def test_document_with_metadata():
    doc = Document(
        source=Path("data/docs/report.pdf"),
        content="Some text",
        metadata={"pages": 10, "file_type": "pdf"},
    )
    assert doc.metadata["pages"] == 10


def test_chunk_fields():
    chunk = Chunk(
        chunk_id="guide.md:0",
        source=Path("data/docs/guide.md"),
        content="First chunk of text",
    )
    assert chunk.chunk_id == "guide.md:0"
    assert chunk.source == Path("data/docs/guide.md")
    assert chunk.content == "First chunk of text"
    assert chunk.metadata == {}


def test_metadata_not_shared_between_instances():
    # Verifies the default_factory=dict pattern works correctly.
    # If metadata were a plain `{}` default, all instances would share the same dict.
    d1 = Document(source=Path("a.md"), content="a")
    d2 = Document(source=Path("b.md"), content="b")
    d1.metadata["key"] = "value"
    assert "key" not in d2.metadata


def test_chunk_source_matches_document_source():
    doc = Document(source=Path("data/docs/notes.txt"), content="Some notes")
    chunk = Chunk(chunk_id="notes.txt:0", source=doc.source, content=doc.content[:50])
    assert chunk.source == doc.source
