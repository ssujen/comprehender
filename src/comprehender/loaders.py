"""Document loaders for TXT, Markdown, PDF, EPUB, directories, and web URLs."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from comprehender.models import LoadedDocument

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".pdf", ".epub"})


def is_url(target: str) -> bool:
    """Return True if target looks like an HTTP(S) URL."""
    parsed = urlparse(target.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Strip standard Project Gutenberg header and footer markers if present."""
    start_match = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE,
    )
    end_match = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        flags=re.IGNORECASE,
    )
    start_idx = start_match.end() if start_match else 0
    end_idx = end_match.start() if end_match else len(text)
    if start_idx < end_idx:
        return text[start_idx:end_idx].strip()
    return text.strip()


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and excessive blank lines while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _build_document(
    title: str,
    source_type: str,
    location: str,
    raw_content: str,
) -> LoadedDocument:
    content = normalize_whitespace(strip_gutenberg_boilerplate(raw_content))
    if not content:
        raise ValueError(f"No readable text extracted from source: {location}")
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    source_id = f"src_{content_hash[:16]}"
    clean_title = title.strip() or Path(location).stem or location
    return LoadedDocument(
        source_id=source_id,
        title=clean_title,
        source_type="url" if source_type == "url" else "file",
        location=location,
        content=content,
        content_hash=content_hash,
    )


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines()[:30]:
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def load_text_file(path: Path) -> LoadedDocument:
    """Load a .txt or .md/.markdown file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1")
    title = _extract_markdown_title(raw, path.stem) if path.suffix.lower() in {".md", ".markdown"} else path.stem
    return _build_document(
        title=title,
        source_type="file",
        location=str(path.resolve()),
        raw_content=raw,
    )


def load_pdf_file(path: Path) -> LoadedDocument:
    """Load a PDF document using PyMuPDF."""
    import pymupdf  # type: ignore[import-untyped]

    pages: list[str] = []
    title = path.stem
    with pymupdf.open(path) as doc:
        meta_title = (doc.metadata or {}).get("title")
        if isinstance(meta_title, str) and meta_title.strip():
            title = meta_title.strip()
        for page in doc:
            page_text = page.get_text("text")
            if page_text and page_text.strip():
                pages.append(page_text.strip())
    return _build_document(
        title=title,
        source_type="file",
        location=str(path.resolve()),
        raw_content="\n\n".join(pages),
    )


def load_epub_file(path: Path) -> LoadedDocument:
    """Load an EPUB book using ebooklib + BeautifulSoup."""
    from ebooklib import ITEM_DOCUMENT, epub  # type: ignore[import-untyped]

    book = epub.read_epub(str(path))
    title_meta = book.get_metadata("DC", "title")
    title = title_meta[0][0] if title_meta and title_meta[0] else path.stem

    sections: list[str] = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for tag in soup(["script", "style", "nav"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        if text and text.strip():
            sections.append(text.strip())

    return _build_document(
        title=str(title),
        source_type="file",
        location=str(path.resolve()),
        raw_content="\n\n".join(sections),
    )


def load_file(path: Path) -> LoadedDocument:
    """Load a single supported local file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return load_text_file(path)
    if suffix == ".pdf":
        return load_pdf_file(path)
    if suffix == ".epub":
        return load_epub_file(path)
    raise ValueError(
        f"Unsupported file extension '{suffix}' for {path}. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def load_url(url: str, timeout: float = 30.0) -> LoadedDocument:
    """Fetch and extract readable article or plain-text book content from an HTTP(S) URL."""
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; Comprehender/0.1; +https://localhost)",
        "Accept": "text/html,text/plain,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    response = httpx.get(url, follow_redirects=True, timeout=timeout, headers=headers)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    parsed = urlparse(str(response.url))
    fallback_title = Path(parsed.path).stem or parsed.netloc

    if "text/plain" in content_type or parsed.path.lower().endswith(".txt"):
        return _build_document(
            title=fallback_title,
            source_type="url",
            location=str(response.url),
            raw_content=response.text,
        )

    html = response.text
    title = fallback_title
    extracted: str | None = None

    try:
        import trafilatura  # type: ignore[import-untyped]

        metadata = trafilatura.extract_metadata(html, default_url=str(response.url))
        if metadata and metadata.title:
            title = metadata.title
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )
    except Exception:  # noqa: BLE001
        extracted = None

    if not extracted or not extracted.strip():
        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        extracted = soup.get_text(separator="\n")

    return _build_document(
        title=title,
        source_type="url",
        location=str(response.url),
        raw_content=extracted,
    )


def load_sources(target: str, timeout: float = 30.0) -> list[LoadedDocument]:
    """Load one or more documents from a URL, single file, or directory."""
    if is_url(target):
        return [load_url(target, timeout=timeout)]

    path = Path(target).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    if path.is_file():
        return [load_file(path)]

    if path.is_dir():
        docs: list[LoadedDocument] = []
        for candidate in sorted(path.rglob("*")):
            if not candidate.is_file():
                continue
            # Skip hidden files or files inside hidden directories
            rel_parts = candidate.relative_to(path).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            docs.append(load_file(candidate))
        if not docs:
            raise ValueError(
                f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {path}"
            )
        return docs

    raise ValueError(f"Unsupported input target: {target}")
