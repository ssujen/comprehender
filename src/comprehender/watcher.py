"""YouTube and local video multimodal watcher (transcript + keyframes + Gemma 4 vision)."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from comprehender.chunker import _is_cjk_dominant, _word_count
from comprehender.config import Settings
from comprehender.extractor import build_language_instruction
from comprehender.models import LoadedDocument, TextChunk, VisualSceneNotes

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".m4v"})

_VTT_TIMESTAMP_RE = re.compile(
    r"(?:(?P<h>\d+):)?(?P<m>\d{2}):(?P<s>\d{2}\.\d{3})\s*-->\s*"
    r"(?:(?P<eh>\d+):)?(?P<em>\d{2}):(?P<es>\d{2}\.\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_END_RE = re.compile(r"[。！？.!?」』\"']\s*$")


@dataclass
class TranscriptCue:
    """A single timestamped subtitle/transcript segment."""

    start_sec: float
    end_sec: float
    text: str


@dataclass
class VideoWindow:
    """A time-bounded narrative segment pairing timestamps with its transcript."""

    index: int
    start_sec: float
    end_sec: float
    transcript: str


@dataclass
class WatchedVideo:
    """Prepared video metadata, transcript windows, and optional cached media file."""

    video_id: str
    title: str
    location: str
    language: str
    duration_sec: float
    transcript_source: str
    video_path: Path | None
    video_time_offset: float
    document: LoadedDocument
    windows: list[VideoWindow]
    chunks: list[TextChunk]


def is_video_url(target: str) -> bool:
    """Return True if target is an HTTP(S) URL (YouTube or other yt-dlp supported video URL)."""
    parsed = urlparse(target.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_playlist_or_channel_url(url: str) -> bool:
    """Detect YouTube playlist or channel URLs that expand to multiple videos."""
    if not is_video_url(url):
        return False
    parsed = urlparse(url.strip())
    path = parsed.path.lower()
    query = parsed.query.lower()
    if "/playlist" in path or "/@" in path or "/channel/" in path or "/c/" in path or path.endswith("/videos"):
        return True
    # Watch URL with an explicit playlist parameter (not a single watch?v=... without list=)
    return "list=" in query and "/watch" not in path


def expand_video_targets(
    target: str,
    *,
    max_videos: int | None = None,
    force_playlist: bool = False,
) -> list[str]:
    """Expand a local video folder or YouTube playlist/channel URL into ordered video targets."""
    raw = target.strip()
    if not is_video_url(raw):
        p = Path(raw).expanduser()
        if p.is_dir():
            files = sorted(
                str(f)
                for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            )
            return files[:max_videos] if max_videos else files
        return [raw]

    if not force_playlist and not is_playlist_or_channel_url(raw):
        return [raw]

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        *_detect_js_runtime_args(),
    ]
    if max_videos and max_videos > 0:
        cmd.extend(["--playlist-end", str(max_videos)])
    cmd.append(raw)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return [raw]

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return [raw]

    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        return [raw]

    urls: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        vid_url = entry.get("webpage_url") or entry.get("url")
        vid_id = entry.get("id")
        if isinstance(vid_url, str) and vid_url.startswith(("http://", "https://")):
            urls.append(vid_url)
        elif isinstance(vid_id, str) and vid_id:
            urls.append(f"https://www.youtube.com/watch?v={vid_id}")
        if max_videos and len(urls) >= max_videos:
            break
    return urls or [raw]


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or H:MM:SS."""
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_ts_parts(h: str | None, m: str, s: str) -> float:
    return (int(h) if h else 0) * 3600.0 + int(m) * 60.0 + float(s)


def _strip_overlap(prev_text: str, new_text: str) -> str:
    """Strip rolling-caption prefix duplication from consecutive YouTube VTT cues."""
    if not prev_text or not new_text:
        return new_text
    if new_text == prev_text:
        return ""
    if new_text.startswith(prev_text):
        return new_text[len(prev_text) :].strip()
    # Check suffix/prefix overlap (common in rolling YouTube auto-captions)
    max_k = min(len(prev_text), len(new_text))
    for k in range(max_k, 3, -1):
        if prev_text.endswith(new_text[:k]):
            return new_text[k:].strip()
    return new_text


def parse_vtt(vtt_text: str) -> list[TranscriptCue]:
    """Parse WebVTT subtitles into clean, deduplicated timestamped cues."""
    cues: list[TranscriptCue] = []
    lines = vtt_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    last_line = ""
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx].strip()
        match = _VTT_TIMESTAMP_RE.search(line)
        if not match:
            idx += 1
            continue

        start_sec = _parse_ts_parts(match.group("h"), match.group("m"), match.group("s"))
        end_sec = _parse_ts_parts(match.group("eh"), match.group("em"), match.group("es"))
        idx += 1

        cue_lines: list[str] = []
        while idx < n and lines[idx].strip():
            raw_line = lines[idx]
            cleaned = html.unescape(_VTT_TAG_RE.sub("", raw_line)).strip()
            if cleaned:
                cue_lines.append(cleaned)
            idx += 1

        if not cue_lines:
            continue

        # YouTube auto-captions repeat the prior line on line 1 while adding line 2
        fresh_parts: list[str] = []
        for part in cue_lines:
            deduped = _strip_overlap(last_line, part)
            if deduped:
                fresh_parts.append(deduped)
                last_line = part

        if not fresh_parts:
            continue

        sep = "" if _is_cjk_dominant("".join(fresh_parts)) else " "
        text = sep.join(fresh_parts).strip()
        if not text:
            continue

        # Skip near-zero duration transition cues that only duplicate text
        if cues and text == cues[-1].text:
            continue

        cues.append(TranscriptCue(start_sec=start_sec, end_sec=max(end_sec, start_sec), text=text))

    return cues


def _join_cues(cues: list[TranscriptCue]) -> str:
    parts = [c.text.strip() for c in cues if c.text.strip()]
    if not parts:
        return ""
    sample = "".join(parts[:6])
    sep = "" if _is_cjk_dominant(sample) else " "
    return sep.join(parts).strip()


def build_video_windows(
    cues: list[TranscriptCue],
    *,
    window_seconds: int = 240,
    max_words: int = 1200,
    overlap_seconds: int = 20,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> list[VideoWindow]:
    """Group timestamped transcript cues into overlapping narrative windows."""
    filtered: list[TranscriptCue] = []
    for cue in cues:
        if start_sec is not None and cue.end_sec <= start_sec:
            continue
        if end_sec is not None and cue.start_sec >= end_sec:
            continue
        filtered.append(cue)

    if not filtered:
        return []

    windows: list[VideoWindow] = []
    current: list[TranscriptCue] = []
    current_words = 0

    for cue in filtered:
        cue_words = max(1, _word_count(cue.text))
        if current:
            span = cue.end_sec - current[0].start_sec
            hit_word_cap = current_words + cue_words > max_words
            hit_time_soft = span >= window_seconds and bool(_SENTENCE_END_RE.search(current[-1].text))
            hit_time_hard = span >= window_seconds * 1.25

            if hit_word_cap or hit_time_soft or hit_time_hard:
                w_start = current[0].start_sec
                w_end = current[-1].end_sec
                windows.append(
                    VideoWindow(
                        index=len(windows),
                        start_sec=w_start,
                        end_sec=w_end,
                        transcript=_join_cues(current),
                    )
                )
                # Build trailing time overlap so narrative continuity crosses window edges
                if overlap_seconds > 0:
                    cutoff = max(w_start, w_end - overlap_seconds)
                    overlap_cues = [c for c in current if c.end_sec > cutoff]
                    # Prevent infinite stalls if a single window is tiny
                    if len(overlap_cues) == len(current):
                        overlap_cues = current[-1:] if len(current) >= 2 else []
                    current = list(overlap_cues)
                    current_words = sum(max(1, _word_count(c.text)) for c in current)
                else:
                    current = []
                    current_words = 0

        current.append(cue)
        current_words += cue_words

    if current:
        windows.append(
            VideoWindow(
                index=len(windows),
                start_sec=current[0].start_sec,
                end_sec=current[-1].end_sec,
                transcript=_join_cues(current),
            )
        )

    return windows


def _detect_js_runtime_args() -> list[str]:
    """Find a local JS runtime (deno/node/bun) so yt-dlp can extract full YouTube formats."""
    for runtime in ("deno", "node", "bun"):
        found = shutil.which(runtime)
        if found:
            return ["--js-runtimes", f"{runtime}:{found}"]
    return []


def _run_yt_dlp(args: list[str], *, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "yt_dlp", *_detect_js_runtime_args(), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"yt-dlp failed (exit {proc.returncode}): {err[-600:]}")
    return proc


def _pick_subtitle_track(
    info: dict[str, Any],
    preferred_lang: str | None,
) -> tuple[str | None, bool]:
    """Select the best available (lang_code, is_auto) caption track from yt-dlp metadata."""
    manual: dict[str, Any] = info.get("subtitles") or {}
    auto: dict[str, Any] = info.get("automatic_captions") or {}

    video_lang_raw = str(info.get("language") or "").strip()
    video_lang_base = video_lang_raw.split("-")[0].lower() if video_lang_raw else ""

    candidates: list[str] = []
    if preferred_lang:
        candidates.append(preferred_lang.strip())
        base = preferred_lang.strip().split("-")[0].lower()
        if base not in candidates:
            candidates.append(base)
    else:
        for code in (video_lang_raw, video_lang_base, "ja", "en"):
            if code and code not in candidates:
                candidates.append(code)

    def _find_match(tracks: dict[str, Any], lang: str) -> str | None:
        if lang in tracks:
            return lang
        if f"{lang}-orig" in tracks:
            return f"{lang}-orig"
        low = lang.lower()
        for key in tracks:
            if key.lower() == low or key.lower().startswith(f"{low}-"):
                return str(key)
        return None

    for lang in candidates:
        hit = _find_match(manual, lang)
        if hit:
            return hit, False
    for lang in candidates:
        hit = _find_match(auto, lang)
        if hit:
            return hit, True
    return None, False


def _transcribe_with_faster_whisper(
    media_path: Path,
    *,
    language: str | None = None,
    model_size: str = "small",
) -> list[TranscriptCue]:
    """Optional local speech-to-text fallback using faster-whisper on CPU (preserves GPU VRAM for Ollama)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "No YouTube subtitles or local .vtt transcript found, and `faster-whisper` is not installed.\n"
            "Install optional speech-to-text support with: uv sync --extra whisper"
        ) from exc

    lang_code = language.split("-")[0].lower() if language else None
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(media_path), language=lang_code, beam_size=1, vad_filter=True)
    cues: list[TranscriptCue] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            cues.append(TranscriptCue(start_sec=float(seg.start), end_sec=float(seg.end), text=txt))
    return cues


def _probe_duration_ffprobe(video_path: Path) -> float:
    if not shutil.which("ffprobe"):
        return 0.0
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        try:
            return float(proc.stdout.strip())
        except ValueError:
            return 0.0
    return 0.0


def extract_window_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    count: int = 2,
    time_offset: float = 0.0,
    max_width: int = 768,
) -> list[str]:
    """Extract `count` evenly spaced interior JPEG frames (base64) using fast ffmpeg input seeking."""
    if not video_path.exists() or count <= 0:
        return []
    if not shutil.which("ffmpeg"):
        raise RuntimeError("`ffmpeg` is required for visual frame extraction but was not found on PATH.")

    local_start = max(0.0, start_sec - time_offset)
    span = max(1.0, end_sec - start_sec)
    timestamps = [local_start + span * ((i + 1) / (count + 1)) for i in range(count)]

    encoded: list[str] = []
    with tempfile.TemporaryDirectory(prefix="comprehender_frames_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, ts in enumerate(timestamps):
            out_file = tmp_path / f"frame_{idx:02d}.jpg"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale='min({max_width},iw)':-2",
                "-q:v",
                "4",
                str(out_file),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0, check=False)
            if proc.returncode == 0 and out_file.exists() and out_file.stat().st_size > 0:
                encoded.append(base64.b64encode(out_file.read_bytes()).decode("ascii"))
    return encoded


def analyze_window_visuals(
    llm: Any,
    window: VideoWindow,
    images_b64: list[str],
    *,
    output_language: str = "auto",
) -> VisualSceneNotes:
    """Use multimodal Gemma 4 vision to extract structured scene, appearance, and on-screen text notes."""
    if not images_b64:
        return VisualSceneNotes()

    lang_rule = build_language_instruction(output_language)
    system_prompt = (
        "You are a visual story analyst inspecting sampled video frames from an illustrated light novel, "
        "manga video, or anime story.\n"
        "- `scene_summary`: 1-2 sentences describing the visual action across the frames.\n"
        "- `characters_visible`: concise visual cues for visible characters (hair, clothing, held items, expressions).\n"
        "- `setting_and_atmosphere`: visual environment, architecture, creatures, lighting, and mood.\n"
        "- `visible_text`: transcribe any legible dialogue boxes, speech bubbles, title cards, or burned-in subtitles "
        "(ignore channel watermarks or logos).\n"
        "- Stay concise and strictly grounded in what is visible in the frames.\n"
        f"{lang_rule}"
    )
    span_label = f"{format_timestamp(window.start_sec)}–{format_timestamp(window.end_sec)}"
    transcript_hint = window.transcript[:500]
    user_prompt = (
        f"VIDEO SEGMENT: {span_label} ({len(images_b64)} sampled frame(s))\n"
        f"ACCOMPANYING NARRATION EXCERPT:\n{transcript_hint}"
    )
    return llm.complete_vision_structured(system_prompt, user_prompt, images_b64, VisualSceneNotes)


def format_visual_enriched_chunk(
    window: VideoWindow,
    visual_notes: VisualSceneNotes | None,
) -> str:
    """Combine visual scene notes and timestamped narration into a single rich extraction chunk."""
    span_label = f"{format_timestamp(window.start_sec)}–{format_timestamp(window.end_sec)}"
    blocks: list[str] = []

    if visual_notes and (
        visual_notes.scene_summary
        or visual_notes.characters_visible
        or visual_notes.setting_and_atmosphere
        or visual_notes.visible_text
    ):
        vis_lines = [f"[VISUAL SCENE NOTES ({span_label})]"]
        if visual_notes.scene_summary:
            vis_lines.append(f"- Scene: {visual_notes.scene_summary}")
        if visual_notes.characters_visible:
            vis_lines.append(f"- Visible Characters: {'; '.join(visual_notes.characters_visible)}")
        if visual_notes.setting_and_atmosphere:
            vis_lines.append(f"- Setting & Atmosphere: {visual_notes.setting_and_atmosphere}")
        if visual_notes.visible_text:
            vis_lines.append(f"- On-Screen Text: {' / '.join(visual_notes.visible_text)}")
        blocks.append("\n".join(vis_lines))

    blocks.append(f"[NARRATION TRANSCRIPT ({span_label})]\n{window.transcript}")
    return "\n\n".join(blocks)


def _download_youtube_media(
    url: str,
    cache_dir: Path,
    *,
    max_height: int,
    start_sec: float | None,
    end_sec: float | None,
    use_cache: bool,
) -> tuple[Path, float]:
    """Download a compact video stream for keyframe extraction (cached across resumable runs)."""
    # Prefer direct HTTPS H.264 (avc1) streams: fast seeking in ffmpeg, avoids HLS/m3u8 403s
    fmt = (
        f"bv*[protocol=https][vcodec^=avc1][height<={max_height}]/"
        f"bv*[protocol=https][ext=mp4][height<={max_height}]/"
        f"bv*[protocol=https][height<={max_height}]/"
        f"bv*[height<={max_height}][ext=mp4]/b[height<={max_height}]"
    )
    if start_sec is not None or end_sec is not None:
        s_tag = int(start_sec or 0)
        e_tag = int(end_sec) if end_sec is not None else "end"
        existing_section = [
            p
            for p in sorted(cache_dir.glob(f"video_{s_tag}_{e_tag}.*"))
            if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ]
        if use_cache and existing_section and existing_section[0].stat().st_size > 0:
            return existing_section[0], float(start_sec or 0.0)
        section_spec = f"*{s_tag}-{'' if end_sec is None else int(end_sec)}"
        _run_yt_dlp(
            [
                "-f",
                fmt,
                "--download-sections",
                section_spec,
                "-o",
                str(cache_dir / f"video_{s_tag}_{e_tag}.%(ext)s"),
                url,
            ],
            timeout=600.0,
        )
        matches = [
            p
            for p in sorted(cache_dir.glob(f"video_{s_tag}_{e_tag}.*"))
            if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ]
        if not matches:
            raise RuntimeError(f"Failed to download video section {section_spec} from {url}")
        return matches[0], float(start_sec or 0.0)

    # Full video download (cached)
    existing = [p for p in sorted(cache_dir.glob("video.*")) if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS]
    if use_cache and existing and existing[0].stat().st_size > 0:
        return existing[0], 0.0

    _run_yt_dlp(
        ["-f", fmt, "-o", str(cache_dir / "video.%(ext)s"), url],
        timeout=900.0,
    )
    matches = [p for p in sorted(cache_dir.glob("video.*")) if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS]
    if not matches:
        raise RuntimeError(f"Failed to download video stream from {url}")
    return matches[0], 0.0


def prepare_watched_video(
    target: str,
    *,
    settings: Settings,
    sub_lang: str | None = None,
    visual: bool = True,
    window_seconds: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    use_cache: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> WatchedVideo:
    """Load metadata, timestamped transcript, windows, and (when visual=True) cached video file."""
    effective_window = window_seconds or settings.watch_window_seconds

    def _notify(msg: str) -> None:
        if on_status:
            on_status(msg)

    if is_video_url(target):
        _notify("Fetching video metadata and caption tracks via yt-dlp...")
        meta_proc = _run_yt_dlp(["--dump-single-json", "--no-download", target], timeout=120.0)
        info: dict[str, Any] = json.loads(meta_proc.stdout)

        video_id = str(info.get("id") or hashlib.sha256(target.encode("utf-8")).hexdigest()[:12])
        title = str(info.get("title") or video_id).strip()
        duration_sec = float(info.get("duration") or 0.0)
        detected_lang = str(info.get("language") or sub_lang or "auto").strip()
        canonical_url = str(info.get("webpage_url") or target)

        cache_dir = settings.watch_cache_dir / video_id
        cache_dir.mkdir(parents=True, exist_ok=True)

        chosen_lang, is_auto = _pick_subtitle_track(info, sub_lang)
        cues: list[TranscriptCue] = []
        transcript_source = ""

        if chosen_lang:
            cached_vtts = sorted(cache_dir.glob(f"sub*.{chosen_lang}.vtt"))
            vtt_path = cached_vtts[0] if (use_cache and cached_vtts) else None
            if vtt_path is None:
                kind_label = "auto-captions" if is_auto else "subtitles"
                _notify(f"Downloading YouTube {kind_label} ({chosen_lang})...")
                sub_flag = "--write-auto-sub" if is_auto else "--write-sub"
                _run_yt_dlp(
                    [
                        sub_flag,
                        "--sub-lang",
                        chosen_lang,
                        "--sub-format",
                        "vtt",
                        "--skip-download",
                        "-o",
                        str(cache_dir / "sub"),
                        target,
                    ],
                    timeout=120.0,
                )
                found = sorted(cache_dir.glob("sub*.vtt"))
                if found:
                    vtt_path = found[0]

            if vtt_path and vtt_path.exists():
                cues = parse_vtt(vtt_path.read_text(encoding="utf-8", errors="replace"))
                transcript_source = (
                    f"youtube_auto_captions:{chosen_lang}"
                    if is_auto
                    else f"youtube_subtitles:{chosen_lang}"
                )
                detected_lang = chosen_lang

        if not cues:
            _notify("No YouTube captions available; downloading audio for local Whisper transcription...")
            audio_candidates = sorted(cache_dir.glob("audio.*"))
            if use_cache and audio_candidates:
                audio_path = audio_candidates[0]
            else:
                _run_yt_dlp(
                    ["-f", "ba[ext=m4a]/ba", "-o", str(cache_dir / "audio.%(ext)s"), target],
                    timeout=600.0,
                )
                audio_candidates = sorted(cache_dir.glob("audio.*"))
                if not audio_candidates:
                    raise RuntimeError(f"Failed to download audio stream for {target}")
                audio_path = audio_candidates[0]
            cues = _transcribe_with_faster_whisper(audio_path, language=sub_lang or detected_lang)
            transcript_source = f"faster_whisper:{sub_lang or detected_lang or 'auto'}"

        video_path: Path | None = None
        video_offset = 0.0
        if visual:
            if not shutil.which("ffmpeg"):
                raise RuntimeError(
                    "`ffmpeg` is required for --visual mode. Install ffmpeg or pass --no-visual."
                )
            _notify(f"Preparing video stream (<= {settings.watch_video_max_height}p) for keyframe analysis...")
            video_path, video_offset = _download_youtube_media(
                target,
                cache_dir,
                max_height=settings.watch_video_max_height,
                start_sec=start_sec,
                end_sec=end_sec,
                use_cache=use_cache,
            )

        location = canonical_url
    else:
        local_path = Path(target).expanduser().resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Video file not found: {target}")
        if local_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported video file '{local_path.suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
            )
        video_id = hashlib.sha256(str(local_path).encode("utf-8")).hexdigest()[:12]
        title = local_path.stem
        duration_sec = _probe_duration_ffprobe(local_path)
        detected_lang = sub_lang or "auto"
        location = str(local_path)
        video_path = local_path if visual else None
        video_offset = 0.0

        # Check for sidecar .vtt subtitle file first
        vtt_candidates = [
            local_path.with_suffix(".vtt"),
            *(sorted(local_path.parent.glob(f"{local_path.stem}.*.vtt"))),
        ]
        sidecar = next((p for p in vtt_candidates if p.exists()), None)
        if sidecar is not None:
            cues = parse_vtt(sidecar.read_text(encoding="utf-8", errors="replace"))
            transcript_source = f"sidecar_vtt:{sidecar.name}"
        else:
            _notify("No sidecar .vtt found; transcribing local video via faster-whisper...")
            cues = _transcribe_with_faster_whisper(local_path, language=sub_lang)
            transcript_source = f"faster_whisper:{sub_lang or 'auto'}"

    windows = build_video_windows(
        cues,
        window_seconds=effective_window,
        max_words=min(settings.chunk_words, 1300),
        overlap_seconds=20,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    if not windows:
        raise ValueError(f"No transcript cues found in the requested time range for: {target}")

    full_transcript = "\n\n".join(w.transcript for w in windows)
    hash_seed = (
        f"video|{video_id}|{int(start_sec or 0)}|{int(end_sec or 0)}|"
        f"visual={visual}|win={effective_window}|{full_transcript}"
    )
    content_hash = hashlib.sha256(hash_seed.encode("utf-8")).hexdigest()
    source_id = f"vid_{video_id[:16]}"

    document = LoadedDocument(
        source_id=source_id,
        title=title,
        source_type="video",
        location=location,
        content=full_transcript,
        content_hash=content_hash,
    )

    chunks: list[TextChunk] = []
    cursor = 0
    total = len(windows)
    for w in windows:
        chunks.append(
            TextChunk(
                index=w.index,
                total_chunks=total,
                text=w.transcript,
                word_count=_word_count(w.transcript),
                char_start=cursor,
                char_end=cursor + len(w.transcript),
            )
        )
        cursor += len(w.transcript) + 2

    return WatchedVideo(
        video_id=video_id,
        title=title,
        location=location,
        language=detected_lang,
        duration_sec=duration_sec,
        transcript_source=transcript_source,
        video_path=video_path,
        video_time_offset=video_offset,
        document=document,
        windows=windows,
        chunks=chunks,
    )


def make_visual_chunk_enricher(
    watched: WatchedVideo,
    llm: Any,
    *,
    output_language: str = "auto",
    frames_per_window: int = 2,
    on_visual_done: Callable[[VideoWindow, int, VisualSceneNotes], None] | None = None,
) -> Callable[[TextChunk], str]:
    """Build a per-chunk callback that extracts keyframes and runs Gemma 4 vision before Stage A."""
    windows_by_index = {w.index: w for w in watched.windows}

    def _enrich(chunk: TextChunk) -> str:
        window = windows_by_index.get(chunk.index)
        if window is None:
            return chunk.text
        if watched.video_path is None or frames_per_window <= 0:
            return format_visual_enriched_chunk(window, None)

        images_b64 = extract_window_frames(
            watched.video_path,
            window.start_sec,
            window.end_sec,
            count=frames_per_window,
            time_offset=watched.video_time_offset,
        )
        visual_notes = (
            analyze_window_visuals(llm, window, images_b64, output_language=output_language)
            if images_b64
            else VisualSceneNotes()
        )
        if on_visual_done:
            on_visual_done(window, len(images_b64), visual_notes)
        return format_visual_enriched_chunk(window, visual_notes)

    return _enrich
