import csv
import logging
import time
from pathlib import Path

import pypdf

from app.core.models import Document

logger = logging.getLogger(__name__)

# File extensions this module knows how to handle.
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".csv", ".xlsx"}


def load_txt(path: Path) -> Document:
    """Reads a plain text or Markdown file as-is."""
    logger.debug("load_txt: %s", path.name)
    content = path.read_text(encoding="utf-8", errors="replace")
    logger.debug("load_txt done: %s — %d chars", path.name, len(content))
    return Document(
        source=path,
        content=content,
        metadata={"file_type": path.suffix.lstrip(".")},
    )


def load_pdf(path: Path) -> Document:
    """Extracts text from all pages of a PDF using pypdf."""
    logger.info("load_pdf: %s", path.name)
    t0 = time.time()
    reader = pypdf.PdfReader(str(path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    content = "\n".join(pages_text)
    logger.info("load_pdf done: %s — %d pages, %d chars, %.2fs",
                path.name, len(reader.pages), len(content), time.time() - t0)
    return Document(
        source=path,
        content=content,
        metadata={"file_type": "pdf", "page_count": len(reader.pages)},
    )


def load_csv(path: Path) -> Document:
    """Reads a CSV file and converts it to a Markdown table."""
    logger.info("load_csv: %s", path.name)
    t0 = time.time()

    encoding = _detect_encoding(path)
    logger.info("load_csv: encoding detected = %s", encoding)

    with path.open(encoding=encoding, errors="replace", newline="") as f:
        sample = f.read(4096)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    logger.info("load_csv: delimiter detected = %r", delimiter)

    rows: list[list[str]] = []
    with path.open(encoding=encoding, errors="replace", newline="") as f:
        for row in csv.reader(f, delimiter=delimiter):
            rows.append(row)

    n_cols = len(rows[0]) if rows else 0
    content = _table_to_markdown(rows) if rows else ""
    logger.info("load_csv done: %s — %d rows × %d cols, %d chars, %.2fs",
                path.name, len(rows), n_cols, len(content), time.time() - t0)
    return Document(
        source=path,
        content=content,
        metadata={"file_type": "csv", "row_count": max(0, len(rows) - 1)},
    )


def _detect_encoding(path: Path) -> str:
    """Returns the first encoding that reads the file without errors."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            path.read_text(encoding=enc)
            logger.debug("_detect_encoding: %s → %s", path.name, enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"  # latin-1 never raises — last resort


def load_excel(path: Path) -> Document:
    """Reads an .xlsx workbook and converts every sheet to a Markdown table."""
    logger.info("load_excel: %s", path.name)
    t0 = time.time()

    import openpyxl
    logger.info("load_excel: calling openpyxl.load_workbook...")
    wb = openpyxl.load_workbook(path, data_only=True)
    logger.info("load_excel: workbook loaded — %d sheet(s): %s", len(wb.sheetnames), wb.sheetnames)

    sections: list[str] = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = [
            [str(cell.value) if cell.value is not None else "" for cell in row]
            for row in ws.iter_rows()
        ]
        logger.info("load_excel: sheet '%s' — %d rows", sheet_name, len(rows))
        if not any(any(cell for cell in row) for row in rows):
            logger.info("load_excel: sheet '%s' is empty, skipping", sheet_name)
            continue
        sections.append(f"## Planilha: {sheet_name}\n\n{_table_to_markdown(rows)}")

    content = "\n\n".join(sections)
    logger.info("load_excel done: %s — %d sheet(s), %d chars, %.2fs",
                path.name, len(wb.sheetnames), len(content), time.time() - t0)
    return Document(
        source=path,
        content=content,
        metadata={"file_type": "xlsx", "sheet_count": len(wb.sheetnames)},
    )


def _table_to_markdown(rows: list[list[str]]) -> str:
    """Converts a list of rows (first row = headers) to a Markdown table string."""
    if not rows:
        return ""
    cleaned = [
        [cell.replace("\r", "").replace("\n", " ").replace("|", "\\|").strip() for cell in row]
        for row in rows
    ]
    headers = cleaned[0]
    n_cols = len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * n_cols) + " |",
    ]
    for row in cleaned[1:]:
        padded = row + [""] * (n_cols - len(row))
        lines.append("| " + " | ".join(padded[:n_cols]) + " |")
    return "\n".join(lines)


# Maps each supported extension to its loader function.
_LOADER_MAP = {
    ".md":   load_txt,
    ".txt":  load_txt,
    ".pdf":  load_pdf,
    ".csv":  load_csv,
    ".xlsx": load_excel,
}


def load_document(path: Path) -> Document:
    """Dispatches to the correct loader based on file extension."""
    ext = path.suffix.lower()
    loader = _LOADER_MAP.get(ext)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{ext}' for file: {path}. "
            f"Supported: {SUPPORTED_EXTENSIONS}"
        )
    return loader(path)


def load_directory(directory: Path) -> list[Document]:
    """Walks a directory recursively and loads every supported file."""
    logger.info("load_directory: %s", directory)
    documents: list[Document] = []
    skipped: list[Path] = []

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.append(load_document(path))
        else:
            skipped.append(path)

    if skipped:
        logger.warning("skipped %d unsupported file(s): %s",
                       len(skipped), [p.name for p in skipped])

    logger.info("load_directory done: %d document(s) loaded", len(documents))
    return documents
