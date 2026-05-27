import logging
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.models import Chunk, Document

logger = logging.getLogger(__name__)

# File types that need table-aware chunking instead of generic text splitting.
_TABULAR_TYPES = {"csv", "xlsx"}


def chunk_document(
    document: Document,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """
    Splits a single Document into a list of Chunks.

    For spreadsheet documents (CSV/Excel), uses table-aware chunking that
    prepends the column headers to every chunk — so the LLM always knows
    which column a value belongs to, even when the chunk starts mid-table.

    For all other documents, uses the standard RecursiveCharacterTextSplitter.
    """
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    file_type = document.metadata.get("file_type", "")
    if file_type in _TABULAR_TYPES:
        table_size = settings.table_chunk_size
        chunks = _chunk_spreadsheet(document, table_size)
        logger.info("chunk_document [table]: %s — %d chunks (table_chunk_size=%d)",
                    document.source.name, len(chunks), table_size)
        return chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    texts = splitter.split_text(document.content)

    chunks: list[Chunk] = []
    for i, text in enumerate(texts):
        chunks.append(
            Chunk(
                chunk_id=f"{document.source.name}:{i}",
                source=document.source,
                content=text,
                metadata={
                    **document.metadata,
                    "chunk_index": i,
                    "total_chunks": len(texts),
                },
            )
        )

    return chunks


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    """Chunks every document in a list and returns all chunks together."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))
    return all_chunks


# ── Spreadsheet-aware chunking ──────────────────────────────────────────────

def _chunk_spreadsheet(document: Document, chunk_size: int) -> list[Chunk]:
    """
    Splits a spreadsheet document into table-aware chunks.

    Excel files may contain multiple sheets, each introduced by a
    '## Planilha: name' heading. Each sheet is split independently so
    its header row is never mixed with another sheet's data.
    """
    content = document.content.strip()
    chunks: list[Chunk] = []
    chunk_index = 0

    for section_title, table_content in _split_into_sections(content):
        for text in _chunk_table(table_content, chunk_size):
            # Re-attach the sheet title so the LLM knows which sheet it's reading
            full_text = f"{section_title}\n\n{text}" if section_title else text
            chunks.append(Chunk(
                chunk_id=f"{document.source.name}:{chunk_index}",
                source=document.source,
                content=full_text,
                metadata={
                    **document.metadata,
                    "chunk_index": chunk_index,
                    "total_chunks": 0,   # patched below once we know the total
                },
            ))
            chunk_index += 1

    # Patch total_chunks now that we know it
    for chunk in chunks:
        chunk.metadata["total_chunks"] = len(chunks)

    return chunks


def _split_into_sections(content: str) -> list[tuple[str, str]]:
    """
    Splits Excel content into (sheet_title, table_content) pairs.

    CSV and single-sheet Excel produce a single section with no title.
    Multi-sheet Excel produces one section per '## Planilha: ...' heading.
    """
    parts = re.split(r"(## Planilha: [^\n]+)", content)

    # No sheet headings — plain CSV or single-sheet without a title block
    if len(parts) == 1:
        return [("", content.strip())]

    sections: list[tuple[str, str]] = []
    i = 1
    while i < len(parts):
        title = parts[i].strip()
        table = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if table:
            sections.append((title, table))
        i += 2

    return sections


def _chunk_table(table_content: str, chunk_size: int) -> list[str]:
    """
    Splits a Markdown table into character-bounded chunks, each starting
    with the two header lines (column names + separator row).

    This guarantees that every chunk is self-contained: the LLM receiving
    chunk N always sees the column names even though it has no prior context.

    Overlap is intentionally omitted for tabular data — rows are independent
    records and repeating the last row of a chunk adds noise, not context.
    """
    lines = [line for line in table_content.split("\n") if line.strip()]

    if len(lines) < 2:
        return [table_content] if table_content.strip() else []

    # First two lines: "| col1 | col2 |" and "| --- | --- |"
    header_block = "\n".join(lines[:2]) + "\n"
    header_size = len(header_block)
    data_lines = lines[2:]

    # Edge case: table with no data rows (headers only)
    if not data_lines:
        return [header_block.rstrip()]

    result: list[str] = []
    current: list[str] = []
    current_size = header_size

    for line in data_lines:
        line_size = len(line) + 1   # +1 for the newline

        if current_size + line_size > chunk_size and current:
            result.append(header_block + "\n".join(current))
            current = [line]
            current_size = header_size + line_size
        else:
            current.append(line)
            current_size += line_size

    if current:
        result.append(header_block + "\n".join(current))

    return result
