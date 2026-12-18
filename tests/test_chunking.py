import pytest

from app.services.chunking import (
    ChunkingStrategy,
    chunk_text,
    fixed_size_chunks,
    recursive_chunks,
)


def test_fixed_chunks_have_requested_size_and_overlap():
    text = "abcdefghij" * 10  # 100 characters
    chunks = fixed_size_chunks(text, chunk_size=40, chunk_overlap=10)
    assert all(len(c) <= 40 for c in chunks)
    assert chunks[0] == text[:40]
    assert chunks[1] == text[30:70]  # starts 10 characters before the first chunk ended
    assert chunks[-1].endswith(text[-5:])


def test_fixed_chunks_short_text_is_one_chunk():
    assert fixed_size_chunks("hello", 100, 10) == ["hello"]


def test_fixed_chunks_empty_text():
    assert fixed_size_chunks("", 100, 10) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, 20), (10, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        fixed_size_chunks("some text", size, overlap)
    with pytest.raises(ValueError):
        recursive_chunks("some text", size, overlap)


def test_recursive_prefers_paragraph_boundaries():
    paragraphs = ["First paragraph " * 5, "Second paragraph " * 5, "Third paragraph " * 5]
    text = "\n\n".join(p.strip() for p in paragraphs)
    chunks = recursive_chunks(text, chunk_size=100, chunk_overlap=0)
    assert len(chunks) == 3
    assert chunks[0].startswith("First") and chunks[1].startswith("Second")


def test_recursive_respects_chunk_size_for_long_text():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = recursive_chunks(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # no content lost: every word appears in at least one chunk
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(500))


def test_recursive_hard_splits_text_without_separators():
    chunks = recursive_chunks("x" * 250, chunk_size=100, chunk_overlap=10)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_recursive_overlap_repeats_text_between_chunks():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = recursive_chunks(text, chunk_size=100, chunk_overlap=30)
    first_words, second_words = chunks[0].split(), chunks[1].split()
    assert set(first_words) & set(second_words)


def test_chunk_text_dispatches_on_strategy():
    text = "para one\n\npara two"
    assert chunk_text(text, ChunkingStrategy.FIXED, 1000, 0) == [text]
    assert chunk_text(text, ChunkingStrategy.RECURSIVE, 10, 0) == ["para one", "para two"]
