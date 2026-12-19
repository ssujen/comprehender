"""Paragraph-aware overlapping text chunker tuned for local Gemma 4 E4B (including CJK/Japanese)."""

from __future__ import annotations

import re

from comprehender.models import TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def _is_cjk_dominant(text: str) -> bool:
    if not text:
        return False
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    return cjk_count > 0 and (cjk_count / max(1, len(text))) >= 0.2


def _word_count(text: str) -> int:
    """Count whitespace words for Latin text and ~2-char word equivalents for CJK text."""
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    if cjk_count == 0:
        return len(text.split())
    non_cjk_words = len(_CJK_CHAR_RE.sub(" ", text).split())
    return (cjk_count + 1) // 2 + non_cjk_words


def _join_sentences(sentences: list[str]) -> str:
    if not sentences:
        return ""
    sample = "".join(sentences[:3])
    sep = "" if _is_cjk_dominant(sample) else " "
    return sep.join(sentences)


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Split an oversized paragraph by sentences (Latin & CJK), falling back to fixed slices."""
    if _word_count(paragraph) <= max_words:
        return [paragraph]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    pieces: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        s_words = _word_count(sentence)
        if s_words > max_words:
            if current:
                pieces.append(_join_sentences(current))
                current = []
                current_words = 0
            if _is_cjk_dominant(sentence):
                char_step = max(2, max_words * 2)
                for idx in range(0, len(sentence), char_step):
                    pieces.append(sentence[idx : idx + char_step])
            else:
                words = sentence.split()
                for idx in range(0, len(words), max_words):
                    pieces.append(" ".join(words[idx : idx + max_words]))
            continue

        if current and current_words + s_words > max_words:
            pieces.append(_join_sentences(current))
            current = [sentence]
            current_words = s_words
        else:
            current.append(sentence)
            current_words += s_words

    if current:
        pieces.append(_join_sentences(current))

    return pieces


def chunk_text(
    text: str,
    max_words: int = 1600,
    overlap_words: int = 150,
) -> list[TextChunk]:
    """Split text into overlapping chunks along paragraph boundaries (supports English and CJK)."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if max_words <= 0:
        raise ValueError("max_words must be positive")
    effective_overlap = max(0, min(overlap_words, max_words // 2))

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_long_paragraph(para, max_words))

    raw_chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        u_words = _word_count(unit)
        if current_units and current_words + u_words > max_words:
            raw_chunks.append("\n\n".join(current_units))
            # Build overlap tail from the end of the previous chunk
            if effective_overlap > 0:
                overlap_units: list[str] = []
                overlap_count = 0
                for prev in reversed(current_units):
                    p_words = _word_count(prev)
                    if overlap_count + p_words <= effective_overlap or not overlap_units:
                        overlap_units.insert(0, prev)
                        overlap_count += p_words
                    else:
                        break
                    if overlap_count >= effective_overlap:
                        break
                # Trim single oversized overlap paragraph to tail words or tail CJK chars
                if len(overlap_units) == 1 and overlap_count > effective_overlap:
                    unit_text = overlap_units[0]
                    if _is_cjk_dominant(unit_text):
                        tail = unit_text[-(effective_overlap * 2) :]
                        overlap_units = [tail]
                        overlap_count = _word_count(tail)
                    else:
                        tail_words = unit_text.split()[-effective_overlap:]
                        overlap_units = [" ".join(tail_words)]
                        overlap_count = len(tail_words)
                current_units = overlap_units
                current_words = overlap_count
            else:
                current_units = []
                current_words = 0

        current_units.append(unit)
        current_words += u_words

    if current_units:
        raw_chunks.append("\n\n".join(current_units))

    total = len(raw_chunks)
    chunks: list[TextChunk] = []
    cursor = 0
    for idx, chunk_body in enumerate(raw_chunks):
        # Approximate character span tracking
        anchor = chunk_body[:80]
        pos = cleaned.find(anchor, max(0, cursor - 2000))
        char_start = pos if pos != -1 else cursor
        char_end = min(len(cleaned), char_start + len(chunk_body))
        cursor = char_end
        chunks.append(
            TextChunk(
                index=idx,
                total_chunks=total,
                text=chunk_body,
                word_count=_word_count(chunk_body),
                char_start=char_start,
                char_end=char_end,
            )
        )

    return chunks
