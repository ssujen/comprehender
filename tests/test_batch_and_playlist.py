"""Tests for YAML batch manifests, YouTube playlist expansion, and fault-isolated BatchIngestor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from comprehender.batch import BatchIngestor, load_batch_manifest
from comprehender.config import Settings
from comprehender.watcher import expand_video_targets, is_playlist_or_channel_url
from tests.test_pipeline import FakePipelineLLM


def test_is_playlist_and_expand_video_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_playlist_or_channel_url("https://www.youtube.com/playlist?list=PL123")
    assert is_playlist_or_channel_url("https://www.youtube.com/@storychannel/videos")
    assert not is_playlist_or_channel_url("https://www.youtube.com/watch?v=abc123")

    # Mock yt-dlp flat-playlist JSON output
    fake_payload = {
        "entries": [
            {"id": "vid1", "webpage_url": "https://www.youtube.com/watch?v=vid1"},
            {"id": "vid2"},
            {"id": "vid3"},
        ]
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(fake_payload), stderr=""),
    )

    urls = expand_video_targets("https://www.youtube.com/playlist?list=PL123", max_videos=2)
    assert urls == [
        "https://www.youtube.com/watch?v=vid1",
        "https://www.youtube.com/watch?v=vid2",
    ]

    # Local folder of videos expands in sorted order
    vdir = tmp_path / "eps"
    vdir.mkdir()
    (vdir / "ep02.mp4").write_bytes(b"")
    (vdir / "ep01.mp4").write_bytes(b"")
    (vdir / "notes.txt").write_text("ignore", encoding="utf-8")
    local_vids = expand_video_targets(str(vdir))
    assert [Path(p).name for p in local_vids] == ["ep01.mp4", "ep02.mp4"]


def test_batch_manifest_and_fault_isolation_dry_run(tmp_path: Path) -> None:
    book_ok = tmp_path / "book1.txt"
    book_ok.write_text(
        "Captain Elena Vance confronted the Aether Guild at Cloudspire Port.", encoding="utf-8"
    )
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(
        """
worlds:
  - name: "Cloudspire Saga"
    lang: en
    sources:
      - type: book
        path: ./book1.txt
      - type: book
        path: ./missing_book.txt
""",
        encoding="utf-8",
    )

    manifest = load_batch_manifest(manifest_file)
    assert len(manifest.worlds) == 1
    assert manifest.worlds[0].name == "Cloudspire Saga"

    ingestor = BatchIngestor(Settings(), llm=FakePipelineLLM())  # type: ignore[arg-type]
    report = ingestor.run_manifest(
        manifest,
        base_dir=tmp_path,
        dry_run=True,
        summarize=False,
    )
    assert report.worlds_processed == ["Cloudspire Saga"]
    assert report.succeeded == 1
    assert report.failed == 1
    assert any(i.status == "ok" and i.chunks_processed == 1 for i in report.items)
    assert any(i.status == "error" for i in report.items)
