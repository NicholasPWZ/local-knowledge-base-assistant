from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    """
    A raw document loaded from disk, before any splitting.

    source   - absolute path to the original file
    content  - full text of the document
    metadata - arbitrary key/value pairs (e.g. page count, file type)
    """
    source: Path
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """
    A single piece of a Document after splitting.

    chunk_id  - stable identifier: "<filename>:<index>", e.g. "guide.md:3"
    source    - path of the Document this chunk came from (for citations)
    content   - the text of this chunk
    metadata  - inherits Document metadata plus chunk-level keys (index, etc.)
    """
    chunk_id: str
    source: Path
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ConversationTurn:
    """
    A single exchange in a conversation session.

    question - what the user asked (original, not rewritten)
    answer   - what the assistant responded
    """
    question: str
    answer: str
