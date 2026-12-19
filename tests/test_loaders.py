"""Tests for TXT, MD, PDF, EPUB, folder, and URL document loaders."""

from pathlib import Path

import httpx
import pymupdf
import pytest
from ebooklib import epub

from comprehender.loaders import (
    is_url,
    load_sources,
    strip_gutenberg_boilerplate,
)


def test_is_url() -> None:
    assert is_url("https://example.com/article")
    assert is_url("http://gutenberg.org/files/1342/1342-0.txt")
    assert not is_url("/tmp/book.epub")
    assert not is_url("notes.md")


def test_strip_gutenberg_boilerplate() -> None:
    raw = (
        "Project Gutenberg header stuff\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***\n"
        "It is a truth universally acknowledged...\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***\n"
        "Footer license text"
    )
    assert strip_gutenberg_boilerplate(raw) == "It is a truth universally acknowledged..."


def test_load_markdown_and_directory_skips_hidden(tmp_path: Path) -> None:
    md_file = tmp_path / "journal.md"
    md_file.write_text("# My Field Journal\n\nMet Captain Vance at the harbor.", encoding="utf-8")
    hidden_dir = tmp_path / ".secret"
    hidden_dir.mkdir()
    (hidden_dir / "ignored.txt").write_text("Should not load", encoding="utf-8")
    (tmp_path / "unsupported.bin").write_bytes(b"\x00\x01")

    docs = load_sources(str(tmp_path))
    assert len(docs) == 1
    assert docs[0].title == "My Field Journal"
    assert "Captain Vance" in docs[0].content
    assert docs[0].source_id.startswith("src_")


def test_load_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Lady Isolde ruled the Glass Citadel.")
    doc.set_metadata({"title": "Chronicles of Glass"})
    doc.save(pdf_path)
    doc.close()

    loaded = load_sources(str(pdf_path))
    assert len(loaded) == 1
    assert loaded[0].title == "Chronicles of Glass"
    assert "Lady Isolde" in loaded[0].content


def test_load_epub(tmp_path: Path) -> None:
    epub_path = tmp_path / "novel.epub"
    book = epub.EpubBook()
    book.set_identifier("id123")
    book.set_title("The Iron Meridian")
    book.set_language("en")
    c1 = epub.EpubHtml(title="Chapter 1", file_name="chap_01.xhtml", lang="en")
    c1.content = "<html><body><h1>Chapter 1</h1><p>Mara joined the Lantern Guild.</p></body></html>"
    book.add_item(c1)
    book.spine = ["nav", c1]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(epub_path), book)

    loaded = load_sources(str(epub_path))
    assert len(loaded) == 1
    assert loaded[0].title == "The Iron Meridian"
    assert "Lantern Guild" in loaded[0].content


def test_load_plain_text_url(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, **kwargs: object) -> httpx.Response:
        return httpx.Response(
            200,
            text="*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\nCaptain Nemo sailed.\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***",
            headers={"content-type": "text/plain; charset=utf-8"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    docs = load_sources("https://example.org/books/nemo.txt")
    assert len(docs) == 1
    assert docs[0].source_type == "url"
    assert docs[0].content == "Captain Nemo sailed."
