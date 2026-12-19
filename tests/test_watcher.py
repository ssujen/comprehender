"""Tests for YouTube/video watcher VTT parsing, windowing, visual enrichment, and CLI watch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from comprehender import cli
from comprehender.chunker import chunk_text
from comprehender.models import LoadedDocument, TextChunk, VisualSceneNotes
from comprehender.watcher import (
    TranscriptCue,
    VideoWindow,
    WatchedVideo,
    _pick_subtitle_track,
    build_video_windows,
    format_timestamp,
    format_visual_enriched_chunk,
    make_visual_chunk_enricher,
    parse_vtt,
)
from tests.test_pipeline import FakePipelineLLM

runner = CliRunner()


SAMPLE_JA_VTT = """WEBVTT
Kind: captions
Language: ja

00:00:00.100 --> 00:00:03.089 align:start position:0%

深い<00:00:00.600><c>森</c><00:00:00.899><c>の</c><00:00:01.100><c>中、</c><00:00:01.799><c>翔は</c><00:00:02.099><c>ジャージ姿で</c>

00:00:03.089 --> 00:00:03.099 align:start position:0%
深い森の中、翔はジャージ姿で


00:00:03.099 --> 00:00:06.089 align:start position:0%
深い森の中、翔はジャージ姿で
立ち尽くす。<00:00:04.300><c>手には</c><00:00:04.800><c>コンビニ袋。</c>

00:00:06.099 --> 00:00:09.189 align:start position:0%
立ち尽くす。手にはコンビニ袋。
中には<00:00:07.500><c>海鮮丼が</c><00:00:08.500><c>入っていた。</c>
"""


def test_parse_vtt_deduplicates_youtube_rolling_japanese_captions() -> None:
    cues = parse_vtt(SAMPLE_JA_VTT)
    assert len(cues) == 3
    joined = "".join(c.text for c in cues)
    assert "深い森の中、翔はジャージ姿で" in joined
    assert "立ち尽くす。手にはコンビニ袋。" in joined
    assert "中には海鮮丼が入っていた。" in joined
    # Should not duplicate the rolled-over line
    assert joined.count("深い森の中") == 1
    assert joined.count("立ち尽くす") == 1


def test_build_video_windows_groups_by_duration_and_respects_range() -> None:
    cues = [
        TranscriptCue(start_sec=i * 30.0, end_sec=(i + 1) * 30.0, text=f"第{i}シーンの出来事。")
        for i in range(10)
    ]
    windows = build_video_windows(cues, window_seconds=90, overlap_seconds=30, start_sec=30.0, end_sec=240.0)
    assert len(windows) >= 2
    assert windows[0].start_sec == 30.0
    assert windows[-1].end_sec <= 270.0
    # Overlap carries trailing cue into next window
    assert windows[1].start_sec < windows[0].end_sec


def test_pick_subtitle_track_prefers_manual_then_auto_in_video_language() -> None:
    info_auto_only = {
        "language": "ja",
        "subtitles": {},
        "automatic_captions": {"en": [], "ja": []},
    }
    assert _pick_subtitle_track(info_auto_only, None) == ("ja", True)

    info_manual = {
        "language": "ja",
        "subtitles": {"ja-JP": []},
        "automatic_captions": {"ja": []},
    }
    assert _pick_subtitle_track(info_manual, None) == ("ja-JP", False)
    assert _pick_subtitle_track(info_auto_only, "en") == ("en", True)


def test_format_timestamp_and_visual_enriched_chunk() -> None:
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3665) == "1:01:05"

    win = VideoWindow(index=0, start_sec=0.0, end_sec=120.0, transcript="翔は森に立っていた。")
    notes = VisualSceneNotes(
        scene_summary="暗いジャージ姿の青年が深い森に立っている。",
        characters_visible=["黒髪の青年（紺色のジャージ、コンビニ袋を所持）"],
        setting_and_atmosphere="苔むした巨大な木々と霧が立ち込める異世界の森",
        visible_text=[],
    )
    enriched = format_visual_enriched_chunk(win, notes)
    assert "[VISUAL SCENE NOTES (00:00–02:00)]" in enriched
    assert "黒髪の青年" in enriched
    assert "[NARRATION TRANSCRIPT (00:00–02:00)]" in enriched
    assert "翔は森に立っていた。" in enriched


def test_cjk_chunking_splits_japanese_without_spaces() -> None:
    sentence = "深い森の中で翔は女剣士レディアと出会い、海鮮丼を振る舞って彼女の隠された力を覚醒させた。"
    long_ja_text = sentence * 120  # ~5,280 Japanese chars with zero spaces
    chunks = chunk_text(long_ja_text, max_words=400, overlap_words=50)
    assert len(chunks) >= 5
    for c in chunks:
        assert c.word_count <= 500
    assert chunks[0].text.startswith("深い森の中で")


def test_cli_watch_dry_run_with_visual_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeVisionPipelineLLM(FakePipelineLLM):
        def __init__(self) -> None:
            self.vision_calls = 0

        def complete_vision_structured(
            self,
            system_prompt: str,
            user_prompt: str,
            images_b64: list[str],
            response_model: type[Any],
        ) -> Any:
            self.vision_calls += 1
            return VisualSceneNotes(
                scene_summary="A young man stands in a misty forest.",
                characters_visible=["Black-haired youth in a dark navy tracksuit"],
                setting_and_atmosphere="Ancient mossy forest",
            )

    fake_video_file = tmp_path / "video.mp4"
    fake_video_file.write_bytes(b"fake")
    win = VideoWindow(index=0, start_sec=0.0, end_sec=60.0, transcript="翔は深い森に迷い込んだ。")
    doc = LoadedDocument(
        source_id="vid_test123",
        title="異世界ライトノベル",
        source_type="video",
        location="https://www.youtube.com/watch?v=test123",
        content=win.transcript,
        content_hash="abc123",
    )
    watched = WatchedVideo(
        video_id="test123",
        title=doc.title,
        location=doc.location,
        language="ja",
        duration_sec=60.0,
        transcript_source="youtube_auto_captions:ja",
        video_path=fake_video_file,
        video_time_offset=0.0,
        document=doc,
        windows=[win],
        chunks=[
            TextChunk(
                index=0,
                total_chunks=1,
                text=win.transcript,
                word_count=10,
                char_start=0,
                char_end=len(win.transcript),
            )
        ],
    )

    fake_llm = FakeVisionPipelineLLM()
    monkeypatch.setattr(cli, "OllamaOpenAIClient", lambda settings: fake_llm)
    monkeypatch.setattr(cli, "prepare_watched_video", lambda *a, **kw: watched)
    monkeypatch.setattr(
        "comprehender.watcher.extract_window_frames",
        lambda *a, **kw: ["ZmFrZV9qcGVn"],
    )

    out_json = tmp_path / "watch_dry.json"
    result = runner.invoke(
        cli.app,
        [
            "watch",
            "https://www.youtube.com/watch?v=test123",
            "--lang",
            "ja",
            "--dry-run",
            "--output-json",
            str(out_json),
        ],
    )
    assert result.exit_code == 0, result.output
    assert fake_llm.vision_calls == 1
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data[0]["source_id"] == "vid_test123"
    assert data[0]["visual_enabled"] is True
    assert len(data[0]["windows"]) == 1


def test_make_visual_chunk_enricher_falls_back_when_no_video() -> None:
    win = VideoWindow(index=0, start_sec=0.0, end_sec=60.0, transcript="Hello world.")
    doc = LoadedDocument(
        source_id="vid_novis",
        title="Audio Only",
        source_type="video",
        location="https://example.com/v",
        content=win.transcript,
        content_hash="h",
    )
    watched = WatchedVideo(
        video_id="novis",
        title="Audio Only",
        location=doc.location,
        language="en",
        duration_sec=60.0,
        transcript_source="youtube_subtitles:en",
        video_path=None,
        video_time_offset=0.0,
        document=doc,
        windows=[win],
        chunks=[TextChunk(index=0, total_chunks=1, text=win.transcript, word_count=2, char_start=0, char_end=12)],
    )
    enrich = make_visual_chunk_enricher(watched, FakePipelineLLM(), frames_per_window=2)
    out = enrich(watched.chunks[0])
    assert "[NARRATION TRANSCRIPT (00:00–01:00)]" in out
    assert "[VISUAL SCENE NOTES" not in out
