"""Tests for SQLite checkpoint store."""

from pathlib import Path

from comprehender.checkpoints import CheckpointStore
from comprehender.models import LoadedDocument


def test_checkpoint_lifecycle(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints.db")
    doc = LoadedDocument(
        source_id="src_1234",
        title="Test Book",
        source_type="file",
        location="/tmp/book.txt",
        content="Hello world",
        content_hash="abc123",
    )
    store.init_document(doc, total_chunks=3)
    assert store.get_completed_chunks("abc123") == set()

    store.mark_chunk_completed("abc123", 0)
    store.mark_chunk_completed("abc123", 1)
    assert store.get_completed_chunks("abc123") == {0, 1}

    progress = store.list_progress()
    assert len(progress) == 1
    assert progress[0]["completed_count"] == 2
    assert progress[0]["status"] == "in_progress"

    store.mark_document_completed("abc123")
    assert store.list_progress()[0]["status"] == "completed"

    store.reset_document("abc123")
    assert store.get_completed_chunks("abc123") == set()
    assert store.list_progress()[0]["status"] == "in_progress"
