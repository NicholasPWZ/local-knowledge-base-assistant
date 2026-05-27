from pathlib import Path

from app.core.models import Document
from app.processing.chunker import chunk_document, chunk_documents


def make_doc(content: str, name: str = "test.md") -> Document:
    return Document(source=Path(f"data/docs/{name}"), content=content)


def test_short_text_produces_one_chunk():
    doc = make_doc("Short text that fits in a single chunk.")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=64)
    assert len(chunks) == 1
    assert chunks[0].content == "Short text that fits in a single chunk."


def test_long_text_produces_multiple_chunks():
    # 600 chars → must produce at least 2 chunks with chunk_size=200
    content = "word " * 120  # 600 characters
    doc = make_doc(content)
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= 2


def test_chunk_id_format():
    doc = make_doc("Some content here.", name="guide.md")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=0)
    assert chunks[0].chunk_id == "guide.md:0"


def test_chunk_ids_are_sequential():
    content = "word " * 120
    doc = make_doc(content, name="notes.txt")
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"notes.txt:{i}"


def test_chunk_inherits_source():
    doc = make_doc("Some text.", name="report.pdf")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=0)
    for chunk in chunks:
        assert chunk.source == doc.source


def test_chunk_inherits_document_metadata():
    doc = Document(
        source=Path("data/docs/file.pdf"),
        content="Some text.",
        metadata={"file_type": "pdf", "page_count": 3},
    )
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=0)
    assert chunks[0].metadata["file_type"] == "pdf"
    assert chunks[0].metadata["page_count"] == 3


def test_chunk_metadata_has_index_and_total():
    content = "word " * 120
    doc = make_doc(content)
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == len(chunks)


def test_overlap_means_chunks_share_text():
    # With overlap, the end of chunk N should appear at the start of chunk N+1.
    content = "alpha " * 100
    doc = make_doc(content)
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=30)
    if len(chunks) >= 2:
        end_of_first = chunks[0].content[-20:]
        assert end_of_first in chunks[1].content


def test_chunk_documents_flattens_all_chunks():
    doc_a = make_doc("word " * 120, name="a.md")
    doc_b = make_doc("word " * 120, name="b.md")
    all_chunks = chunk_documents([doc_a, doc_b])
    sources = {c.source.name for c in all_chunks}
    assert "a.md" in sources
    assert "b.md" in sources
