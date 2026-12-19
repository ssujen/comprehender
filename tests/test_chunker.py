"""Tests for paragraph-aware overlapping chunker."""

import pytest

from comprehender.chunker import chunk_text


def test_chunk_text_empty() -> None:
    assert chunk_text("   \n\n ") == []


def test_chunk_text_single_chunk() -> None:
    text = "Paragraph one with a few words.\n\nParagraph two with a few more words."
    chunks = chunk_text(text, max_words=100, overlap_words=20)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].total_chunks == 1
    assert chunks[0].word_count == 13


def test_chunk_text_multiple_chunks_with_overlap() -> None:
    paragraphs = [f"Paragraph {i} " + " ".join(f"word{i}_{j}" for j in range(30)) for i in range(6)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, max_words=70, overlap_words=35)
    assert len(chunks) >= 3
    assert all(c.total_chunks == len(chunks) for c in chunks)
    # Overlap means the end of chunk 0 appears at the start of chunk 1
    assert "Paragraph 1" in chunks[0].text
    assert "Paragraph 1" in chunks[1].text


def test_chunk_text_splits_oversized_paragraph() -> None:
    long_para = ". ".join(f"Sentence number {i} has several words in it" for i in range(40)) + "."
    chunks = chunk_text(long_para, max_words=50, overlap_words=10)
    assert len(chunks) >= 4
    assert all(c.word_count <= 65 for c in chunks)


def test_chunk_text_invalid_max_words() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello world", max_words=0)
