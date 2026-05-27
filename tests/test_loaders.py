from pathlib import Path

import pytest

from app.ingestion.loaders import load_directory, load_document, load_txt, load_pdf

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_txt():
    doc = load_txt(FIXTURES / "sample.txt")
    assert "plain text file" in doc.content
    assert doc.source == FIXTURES / "sample.txt"
    assert doc.metadata["file_type"] == "txt"


def test_load_markdown():
    doc = load_txt(FIXTURES / "sample.md")
    assert "markdown" in doc.content.lower()
    assert doc.metadata["file_type"] == "md"


def test_load_pdf():
    doc = load_pdf(FIXTURES / "sample.pdf")
    assert "sample PDF" in doc.content
    assert doc.metadata["file_type"] == "pdf"
    assert doc.metadata["page_count"] == 1


def test_load_document_dispatches_txt():
    doc = load_document(FIXTURES / "sample.txt")
    assert doc.content != ""


def test_load_document_dispatches_md():
    doc = load_document(FIXTURES / "sample.md")
    assert doc.content != ""


def test_load_document_dispatches_pdf():
    doc = load_document(FIXTURES / "sample.pdf")
    assert doc.content != ""


def test_load_document_raises_on_unsupported(tmp_path):
    bad_file = tmp_path / "file.csv"
    bad_file.write_text("a,b,c")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(bad_file)


def test_load_directory(tmp_path):
    (tmp_path / "a.txt").write_text("file a content")
    (tmp_path / "b.md").write_text("# file b")
    (tmp_path / "ignore.csv").write_text("not loaded")

    docs = load_directory(tmp_path)

    assert len(docs) == 2
    sources = {d.source.name for d in docs}
    assert sources == {"a.txt", "b.md"}


def test_load_directory_is_recursive(tmp_path):
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (tmp_path / "root.txt").write_text("root")
    (subdir / "nested.txt").write_text("nested")

    docs = load_directory(tmp_path)
    names = {d.source.name for d in docs}
    assert names == {"root.txt", "nested.txt"}
