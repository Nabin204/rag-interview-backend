"""Step 2 of ingestion: split long text into smaller chunks.

Two strategies, both written by hand (no LangChain):
  * fixed     - cut every `chunk_size` characters, sliding back by `chunk_overlap`.
  * recursive - try to cut at natural boundaries (paragraph, line, sentence, word)
                and only fall back to hard cuts when a piece is still too big.
"""
from enum import Enum

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

# Recursive splitting tries these separators in order, biggest boundary first.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be 0 or more and smaller than chunk_size.")


def fixed_size_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Cut the text into equal windows; each window starts `chunk_size - overlap` after the last."""
    validate_chunk_params(chunk_size, chunk_overlap)
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break  # the window already reached the end; another one would be pure overlap
    return chunks


def _merge(pieces: list[str], separator: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Glue small pieces together up to `chunk_size`, keeping some overlap between chunks."""
    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(separator.join(current)) + len(separator) + len(piece) > chunk_size:
            chunks.append(separator.join(current))
            # Drop pieces from the front until the tail is small enough to be the overlap
            # and the new piece fits next to it.
            while current and (
                len(separator.join(current)) > chunk_overlap
                or len(separator.join(current)) + len(separator) + len(piece) > chunk_size
            ):
                current.pop(0)
        current.append(piece)
    if current:
        chunks.append(separator.join(current))
    return chunks


def _split_recursive(
    text: str, separators: list[str], chunk_size: int, chunk_overlap: int
) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    # Pick the first separator that actually occurs in this text.
    separator, remaining = separators[-1], []
    for index, candidate in enumerate(separators):
        if candidate == "" or candidate in text:
            separator, remaining = candidate, separators[index + 1 :]
            break

    if separator == "":  # nothing natural left to split on: hard cut
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    pieces: list[str] = []
    for part in text.split(separator):
        if part.strip():
            pieces.extend(_split_recursive(part, remaining, chunk_size, chunk_overlap))
    return _merge(pieces, separator, chunk_size, chunk_overlap)


def recursive_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    validate_chunk_params(chunk_size, chunk_overlap)
    chunks = _split_recursive(text, SEPARATORS, chunk_size, chunk_overlap)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def chunk_text(
    text: str, strategy: ChunkingStrategy, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Split `text` with the strategy the user selected."""
    if strategy == ChunkingStrategy.FIXED:
        return fixed_size_chunks(text, chunk_size, chunk_overlap)
    return recursive_chunks(text, chunk_size, chunk_overlap)
