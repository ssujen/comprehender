"""Local Story Project workspace store, Markdown/EPUB export, opt-in Graph publishing, and Orchestrator."""

from __future__ import annotations

import hashlib
import html
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from comprehender.config import Settings
from comprehender.graph import FalkorGraphStore
from comprehender.llm import OllamaOpenAIClient, StoryLLM
from comprehender.models import (
    ExtractedCharacter,
    ExtractedEvent,
    ExtractedLocation,
    ExtractedOrganization,
    ExtractedRelationship,
    LoadedDocument,
)
from comprehender.search import HybridSearchIndex
from comprehender.story.architect import StoryArchitect
from comprehender.story.behavior import CharacterBehaviorEngine
from comprehender.story.harmonizer import StoryHarmonizer
from comprehender.story.models import (
    CharacterLiveState,
    CriticReport,
    MidStoryInjectionResult,
    SceneBeat,
    SceneBehaviorBrief,
    SceneStateDelta,
    StoryBible,
    StoryBrief,
    StoryOutline,
    StoryState,
    slugify,
)
from comprehender.story.retriever import StoryContextRetriever
from comprehender.story.writer import (
    SceneWriterEngine,
    apply_state_delta,
    initialize_story_state,
)


class StoryProjectStore:
    """Manages local Story Project directories under `data/stories/<slug>/`."""

    def __init__(self, stories_dir: Path) -> None:
        self.stories_dir = stories_dir
        self.stories_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, slug: str) -> Path:
        safe = slugify(slug)
        return self.stories_dir / safe

    def exists(self, slug: str) -> bool:
        return (self.project_dir(slug) / "brief.yaml").exists()

    def list_projects(self) -> list[dict[str, Any]]:
        """Return lightweight summaries of all local Story Projects."""
        items: list[dict[str, Any]] = []
        if not self.stories_dir.exists():
            return items
        for child in sorted(self.stories_dir.iterdir()):
            brief_path = child / "brief.yaml"
            if not child.is_dir() or not brief_path.exists():
                continue
            try:
                brief = self.load_brief(child.name)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("Skipping invalid story brief %s: %s", child.name, exc)
                continue
            outline = self.load_outline(child.name)
            state = self.load_state(child.name)
            total_scenes = len(outline.all_scenes()) if outline else 0
            drafted_scenes = len(state.completed_scenes) if state else 0
            items.append(
                {
                    "slug": brief.slug,
                    "title": brief.title,
                    "format": brief.format,
                    "remix_mode": brief.remix_mode,
                    "language": brief.language,
                    "primary_world_name": brief.primary_world_name,
                    "character_count": len(brief.characters),
                    "event_count": len(brief.events),
                    "has_bible": (child / "bible.json").exists(),
                    "has_outline": outline is not None,
                    "drafted_scenes": drafted_scenes,
                    "total_scenes": total_scenes,
                    "updated_at": datetime.fromtimestamp(
                        brief_path.stat().st_mtime, tz=UTC
                    ).isoformat(),
                }
            )
        return items

    # ---- Brief (YAML) ----

    def save_brief(self, brief: StoryBrief) -> Path:
        pdir = self.project_dir(brief.slug)
        pdir.mkdir(parents=True, exist_ok=True)
        path = pdir / "brief.yaml"
        payload = brief.model_dump(mode="json")
        path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path

    def load_brief(self, slug: str) -> StoryBrief:
        path = self.project_dir(slug) / "brief.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Story project not found: {slug}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return StoryBrief.model_validate(raw)

    # ---- Bible (JSON) ----

    def save_bible(self, slug: str, bible: StoryBible) -> Path:
        path = self.project_dir(slug) / "bible.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(bible.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_bible(self, slug: str) -> StoryBible | None:
        path = self.project_dir(slug) / "bible.json"
        if not path.exists():
            return None
        return StoryBible.model_validate_json(path.read_text(encoding="utf-8"))

    # ---- Outline (JSON) ----

    def save_outline(self, slug: str, outline: StoryOutline) -> Path:
        path = self.project_dir(slug) / "outline.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(outline.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_outline(self, slug: str) -> StoryOutline | None:
        path = self.project_dir(slug) / "outline.json"
        if not path.exists():
            return None
        return StoryOutline.model_validate_json(path.read_text(encoding="utf-8"))

    # ---- Live State (JSON) ----

    def save_state(self, slug: str, state: StoryState) -> Path:
        path = self.project_dir(slug) / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_state(self, slug: str) -> StoryState | None:
        path = self.project_dir(slug) / "state.json"
        if not path.exists():
            return None
        return StoryState.model_validate_json(path.read_text(encoding="utf-8"))

    # ---- Pre-scene Behavior Briefs ----

    def save_behavior(self, slug: str, behavior: SceneBehaviorBrief) -> Path:
        bdir = self.project_dir(slug) / "behavior"
        bdir.mkdir(parents=True, exist_ok=True)
        path = bdir / f"{behavior.scene_id}.json"
        path.write_text(behavior.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_behavior(self, slug: str, scene_id: str) -> SceneBehaviorBrief | None:
        path = self.project_dir(slug) / "behavior" / f"{scene_id}.json"
        if not path.exists():
            return None
        return SceneBehaviorBrief.model_validate_json(path.read_text(encoding="utf-8"))

    # ---- Scene Prose ----

    def scene_path(self, slug: str, scene_id: str) -> Path:
        return self.project_dir(slug) / "scenes" / f"{scene_id}.md"

    def save_scene_prose(self, slug: str, scene_id: str, prose: str) -> Path:
        sdir = self.project_dir(slug) / "scenes"
        sdir.mkdir(parents=True, exist_ok=True)
        path = sdir / f"{scene_id}.md"
        # Save timestamped backup if revising an existing scene
        if path.exists():
            rev_dir = sdir / "revisions"
            rev_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            (rev_dir / f"{scene_id}_{stamp}.md").write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        path.write_text(prose.strip() + "\n", encoding="utf-8")
        return path

    def load_scene_prose(self, slug: str, scene_id: str) -> str | None:
        path = self.scene_path(slug, scene_id)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def list_scene_texts(self, slug: str) -> dict[str, str]:
        sdir = self.project_dir(slug) / "scenes"
        if not sdir.exists():
            return {}
        texts: dict[str, str] = {}
        for f in sorted(sdir.glob("*.md")):
            texts[f.stem] = f.read_text(encoding="utf-8")
        return texts

    # ---- Full Project Snapshot ----

    def load_full_project(self, slug: str) -> dict[str, Any]:
        brief = self.load_brief(slug)
        bible = self.load_bible(slug)
        outline = self.load_outline(slug)
        state = self.load_state(slug)
        scenes = self.list_scene_texts(slug)
        behaviors: dict[str, Any] = {}
        if outline:
            for sc in outline.all_scenes():
                beh = self.load_behavior(slug, sc.scene_id)
                if beh:
                    behaviors[sc.scene_id] = beh.model_dump()
        return {
            "brief": brief.model_dump(),
            "bible": bible.model_dump() if bible else None,
            "outline": outline.model_dump() if outline else None,
            "state": state.model_dump() if state else None,
            "scenes": scenes,
            "behaviors": behaviors,
        }

    # ---- Export: Markdown & EPUB ----

    def export_markdown(self, slug: str, *, output_path: Path | None = None) -> Path:
        """Compile all drafted scenes into a single formatted Markdown book."""
        brief = self.load_brief(slug)
        bible = self.load_bible(slug)
        outline = self.load_outline(slug)
        scenes = self.list_scene_texts(slug)

        lines: list[str] = [f"# {brief.title}", ""]
        if bible and bible.premise:
            lines.extend([f"*{bible.premise}*", ""])
        if outline and outline.logline:
            lines.extend([f"> {outline.logline}", ""])
        lines.append("---")
        lines.append("")

        if outline:
            for chapter in outline.chapters:
                lines.append(f"## Chapter {chapter.chapter_number}: {chapter.title}")
                lines.append("")
                for idx, sc in enumerate(chapter.scenes):
                    prose = scenes.get(sc.scene_id, "").strip()
                    if not prose:
                        prose = f"*[Scene {sc.scene_id} — {sc.title} not yet drafted]*"
                    lines.append(prose)
                    lines.append("")
                    if idx + 1 < len(chapter.scenes):
                        lines.append("* * *")
                        lines.append("")
        else:
            for sid, prose in scenes.items():
                lines.append(f"## {sid}")
                lines.append("")
                lines.append(prose.strip())
                lines.append("")

        exp_dir = self.project_dir(slug) / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        dest = output_path or (exp_dir / f"{brief.slug}.md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return dest

    def export_epub(self, slug: str, *, output_path: Path | None = None) -> Path:
        """Compile all drafted chapters into an EPUB ebook using ebooklib."""
        from ebooklib import epub

        brief = self.load_brief(slug)
        outline = self.load_outline(slug)
        scenes = self.list_scene_texts(slug)

        book = epub.EpubBook()
        book.set_identifier(f"comprehender-story-{brief.slug}")
        book.set_title(brief.title)
        lang_code = "ja" if brief.language.lower() in {"ja", "jp", "japanese"} else "en"
        book.set_language(lang_code)
        book.add_author("Comprehender Storyteller")

        epub_chapters: list[epub.EpubHtml] = []
        toc_items: list[epub.EpubHtml] = []

        def _prose_to_html(text: str) -> str:
            blocks = [b.strip() for b in text.strip().split("\n\n") if b.strip()]
            rendered: list[str] = []
            for blk in blocks:
                if blk.startswith("#"):
                    heading = blk.lstrip("#").strip()
                    rendered.append(f"<h3>{html.escape(heading)}</h3>")
                else:
                    para = html.escape(blk).replace("\n", "<br/>")
                    rendered.append(f"<p>{para}</p>")
            return "\n".join(rendered)

        if outline and outline.chapters:
            for ch in outline.chapters:
                parts = [f"<h1>Chapter {ch.chapter_number}: {html.escape(ch.title)}</h1>"]
                for idx, sc in enumerate(ch.scenes):
                    prose = scenes.get(sc.scene_id, "").strip()
                    if prose:
                        parts.append(_prose_to_html(prose))
                    else:
                        parts.append(f"<p><em>[Scene {html.escape(sc.scene_id)} not yet drafted]</em></p>")
                    if idx + 1 < len(ch.scenes):
                        parts.append("<hr/>")
                item = epub.EpubHtml(
                    title=f"Chapter {ch.chapter_number}: {ch.title}",
                    file_name=f"chapter_{ch.chapter_number:02d}.xhtml",
                    lang=lang_code,
                )
                item.content = "\n".join(parts)
                book.add_item(item)
                epub_chapters.append(item)
                toc_items.append(item)
        else:
            item = epub.EpubHtml(title=brief.title, file_name="story.xhtml", lang=lang_code)
            body = "\n".join(_prose_to_html(p) for p in scenes.values()) or "<p></p>"
            item.content = f"<h1>{html.escape(brief.title)}</h1>\n{body}"
            book.add_item(item)
            epub_chapters.append(item)
            toc_items.append(item)

        book.toc = tuple(toc_items)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", *epub_chapters]

        exp_dir = self.project_dir(slug) / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        dest = output_path or (exp_dir / f"{brief.slug}.epub")
        dest.parent.mkdir(parents=True, exist_ok=True)
        epub.write_epub(str(dest), book, {})
        return dest


class StoryOrchestrator:
    """High-level coordinator shared identically by CLI (`comprehender story`) and Web Studio."""

    def __init__(
        self,
        settings: Settings,
        *,
        graph: FalkorGraphStore,
        story_llm: StoryLLM | None = None,
        store: StoryProjectStore | None = None,
    ) -> None:
        self.settings = settings
        self.graph = graph
        self.story_settings = settings.for_story_llm()
        self.llm: StoryLLM = story_llm or OllamaOpenAIClient(self.story_settings)
        self.store = store or StoryProjectStore(settings.stories_dir)

        self.retriever = StoryContextRetriever(graph)
        self.harmonizer = StoryHarmonizer(self.llm)
        self.architect = StoryArchitect(self.llm)
        self.behavior_engine = CharacterBehaviorEngine(self.llm)
        self.writer = SceneWriterEngine(self.llm)

    def create_or_update_brief(self, brief: StoryBrief) -> StoryBrief:
        brief.slug = slugify(brief.slug or brief.title)
        if brief.primary_world_id and not brief.primary_world_name:
            w = self.graph.find_world(brief.primary_world_id)
            if w:
                brief.primary_world_id = str(w["id"])
                brief.primary_world_name = str(w.get("name") or "")
        self.store.save_brief(brief)
        return brief

    # ---- Stage 1: Harmonize ----

    def harmonize(self, slug: str) -> StoryBible:
        brief = self.store.load_brief(slug)
        bundle = self.retriever.retrieve_for_brief(brief)
        bible = self.harmonizer.harmonize(brief, bundle)
        self.store.save_bible(slug, bible)
        # Seed initial StoryState if none exists yet
        if self.store.load_state(slug) is None:
            self.store.save_state(slug, initialize_story_state(bible))
        return bible

    # ---- Stage 2: Outline ----

    def generate_outline(self, slug: str) -> StoryOutline:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        if bible is None:
            bible = self.harmonize(slug)
        outline = self.architect.generate_outline(brief, bible)
        self.store.save_outline(slug, outline)
        return outline

    def revise_outline(self, slug: str, feedback: str) -> StoryOutline:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        if bible is None or outline is None:
            raise ValueError("Harmonize StoryBible and generate StoryOutline before revising.")
        revised = self.architect.revise_outline(brief, bible, outline, feedback)
        self.store.save_outline(slug, revised)
        return revised

    # ---- Stage 3a: Behavior Forecast ----

    def predict_behavior(self, slug: str, scene_id: str) -> SceneBehaviorBrief:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        if bible is None or outline is None:
            raise ValueError("StoryBible and StoryOutline are required before behavior prediction.")
        scene = outline.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Scene not found in outline: {scene_id}")
        state = self.store.load_state(slug) or initialize_story_state(bible)
        behavior = self.behavior_engine.predict_scene_behavior(brief, bible, scene, state)
        self.store.save_behavior(slug, behavior)
        return behavior

    # ---- Stage 3b: Draft Scene (sync & streaming) ----

    def _previous_scene_tail(self, slug: str, outline: StoryOutline, scene_id: str) -> str:
        all_scenes = outline.all_scenes()
        for idx, sc in enumerate(all_scenes):
            if sc.scene_id == scene_id and idx > 0:
                prev_id = all_scenes[idx - 1].scene_id
                prev_text = self.store.load_scene_prose(slug, prev_id) or ""
                return prev_text[-1200:]
        return ""

    def _prepare_scene_context(
        self, slug: str, scene_id: str, *, auto_behavior: bool = True
    ) -> tuple[StoryBrief, StoryBible, StoryOutline, SceneBeat, StoryState, SceneBehaviorBrief | None, str]:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        if bible is None or outline is None:
            raise ValueError("StoryBible and StoryOutline are required before drafting scenes.")
        scene = outline.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Scene not found in outline: {scene_id}")
        state = self.store.load_state(slug) or initialize_story_state(bible)
        behavior = self.store.load_behavior(slug, scene_id)
        if behavior is None and auto_behavior:
            behavior = self.behavior_engine.predict_scene_behavior(brief, bible, scene, state)
            self.store.save_behavior(slug, behavior)
        prev_tail = self._previous_scene_tail(slug, outline, scene_id)
        return brief, bible, outline, scene, state, behavior, prev_tail

    def _finalize_drafted_scene(
        self,
        slug: str,
        brief: StoryBrief,
        outline: StoryOutline,
        scene: SceneBeat,
        state: StoryState,
        prose: str,
        *,
        status: Literal["drafted", "revised"] = "drafted",
    ) -> tuple[StoryState, SceneStateDelta]:
        self.store.save_scene_prose(slug, scene.scene_id, prose)
        scene.status = status
        self.store.save_outline(slug, outline)
        delta = self.writer.extract_state_delta(
            brief=brief,
            scene=scene,
            state=state,
            drafted_prose=prose,
        )
        new_state = apply_state_delta(state, scene.scene_id, delta)
        self.store.save_state(slug, new_state)
        return new_state, delta

    def draft_scene(
        self,
        slug: str,
        scene_id: str,
        *,
        run_critic: bool = False,
    ) -> dict[str, Any]:
        """Draft a scene synchronously, update continuity state, and optionally run the Critic."""
        brief, bible, outline, scene, state, behavior, prev_tail = self._prepare_scene_context(
            slug, scene_id, auto_behavior=True
        )
        prose = self.writer.draft_scene(
            brief=brief,
            bible=bible,
            outline=outline,
            scene=scene,
            state=state,
            behavior=behavior,
            previous_scene_tail=prev_tail,
        )
        new_state, delta = self._finalize_drafted_scene(
            slug, brief, outline, scene, state, prose, status="drafted"
        )
        critic: CriticReport | None = None
        if run_critic:
            critic = self.writer.critique_scene(
                brief=brief,
                bible=bible,
                scene=scene,
                state=new_state,
                drafted_prose=prose,
            )
        return {
            "scene_id": scene_id,
            "prose": prose,
            "behavior": behavior.model_dump() if behavior else None,
            "state": new_state.model_dump(),
            "delta": delta.model_dump(),
            "critic": critic.model_dump() if critic else None,
        }

    def stream_draft_scene(self, slug: str, scene_id: str) -> Iterator[dict[str, Any]]:
        """Yield structured progress/token/completion events while drafting a scene."""
        brief, bible, outline, scene, state, behavior, prev_tail = self._prepare_scene_context(
            slug, scene_id, auto_behavior=True
        )
        if behavior is not None:
            yield {"event": "behavior", "data": behavior.model_dump()}

        chunks: list[str] = []
        for token in self.writer.stream_draft_scene(
            brief=brief,
            bible=bible,
            outline=outline,
            scene=scene,
            state=state,
            behavior=behavior,
            previous_scene_tail=prev_tail,
        ):
            chunks.append(token)
            yield {"event": "token", "data": {"text": token}}

        prose = "".join(chunks).strip()
        new_state, delta = self._finalize_drafted_scene(
            slug, brief, outline, scene, state, prose, status="drafted"
        )
        yield {
            "event": "done",
            "data": {
                "scene_id": scene_id,
                "prose": prose,
                "state": new_state.model_dump(),
                "delta": delta.model_dump(),
            },
        }

    def critique_scene(self, slug: str, scene_id: str) -> CriticReport:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        prose = self.store.load_scene_prose(slug, scene_id)
        if bible is None or outline is None or prose is None:
            raise ValueError(f"Drafted scene prose not found for {scene_id}.")
        scene = outline.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Scene not found in outline: {scene_id}")
        state = self.store.load_state(slug) or initialize_story_state(bible)
        return self.writer.critique_scene(
            brief=brief,
            bible=bible,
            scene=scene,
            state=state,
            drafted_prose=prose,
        )

    def revise_scene(self, slug: str, scene_id: str, feedback: str) -> dict[str, Any]:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        current_prose = self.store.load_scene_prose(slug, scene_id)
        if bible is None or outline is None or current_prose is None:
            raise ValueError(f"Drafted scene prose not found for {scene_id}.")
        scene = outline.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Scene not found in outline: {scene_id}")
        state = self.store.load_state(slug) or initialize_story_state(bible)
        revised_prose = self.writer.revise_scene(
            brief=brief,
            bible=bible,
            scene=scene,
            state=state,
            current_prose=current_prose,
            feedback=feedback,
        )
        new_state, delta = self._finalize_drafted_scene(
            slug, brief, outline, scene, state, revised_prose, status="revised"
        )
        return {
            "scene_id": scene_id,
            "prose": revised_prose,
            "state": new_state.model_dump(),
            "delta": delta.model_dump(),
        }

    def stream_revise_scene(
        self, slug: str, scene_id: str, feedback: str
    ) -> Iterator[dict[str, Any]]:
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        outline = self.store.load_outline(slug)
        current_prose = self.store.load_scene_prose(slug, scene_id)
        if bible is None or outline is None or current_prose is None:
            raise ValueError(f"Drafted scene prose not found for {scene_id}.")
        scene = outline.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Scene not found in outline: {scene_id}")
        state = self.store.load_state(slug) or initialize_story_state(bible)

        chunks: list[str] = []
        for token in self.writer.stream_revise_scene(
            brief=brief,
            bible=bible,
            scene=scene,
            state=state,
            current_prose=current_prose,
            feedback=feedback,
        ):
            chunks.append(token)
            yield {"event": "token", "data": {"text": token}}

        revised_prose = "".join(chunks).strip()
        new_state, delta = self._finalize_drafted_scene(
            slug, brief, outline, scene, state, revised_prose, status="revised"
        )
        yield {
            "event": "done",
            "data": {
                "scene_id": scene_id,
                "prose": revised_prose,
                "state": new_state.model_dump(),
                "delta": delta.model_dump(),
            },
        }

    # ---- Stage 4: Mid-Story DB Entity Injection ----

    def inject_entity(
        self,
        slug: str,
        *,
        entity_label: Literal["Character", "Event", "Location"],
        entity_ref: str,
        integration_note: str = "",
    ) -> MidStoryInjectionResult:
        """Pull a new DB Character, Event, or Location into an active StoryBible & StoryState."""
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        if bible is None:
            raise ValueError("Harmonize the StoryBible before injecting mid-story entities.")
        state = self.store.load_state(slug) or initialize_story_state(bible)

        dossier = self.graph.get_entity_detail(entity_label, entity_ref)
        if dossier is None:
            raise ValueError(f"{entity_label} not found in FalkorDB: {entity_ref}")

        result = self.harmonizer.harmonize_mid_story_injection(
            brief=brief,
            bible=bible,
            state=state,
            entity_label=entity_label,
            entity_dossier=dossier,
            integration_note=integration_note,
        )

        if entity_label == "Character" and result.harmonized_character is not None:
            ch = result.harmonized_character
            bible.cast.append(ch)
            state.character_states[ch.name] = CharacterLiveState(
                name=ch.name,
                location=ch.starting_location,
                status="active",
                emotional_state="entering story",
                active_goals=list(ch.goals[:4]),
            )
        elif entity_label == "Event" and result.harmonized_event is not None:
            bible.adapted_events.append(result.harmonized_event)
        elif entity_label == "Location" and result.harmonized_location is not None:
            bible.locations.append(result.harmonized_location)

        if result.new_plot_hooks:
            state.open_plot_threads = list(
                dict.fromkeys(state.open_plot_threads + result.new_plot_hooks)
            )
        if result.relationship_hooks:
            state.relationship_updates = list(
                dict.fromkeys(state.relationship_updates + result.relationship_hooks)
            )

        self.store.save_bible(slug, bible)
        self.store.save_state(slug, state)
        return result

    # ---- Opt-in Publish Generated Story back into FalkorDB ----

    def publish_to_graph(
        self,
        slug: str,
        *,
        world_name: str | None = None,
    ) -> dict[str, Any]:
        """Persist a finished story into FalkorDB as an isolated `origin='generated'` World."""
        brief = self.store.load_brief(slug)
        bible = self.store.load_bible(slug)
        if bible is None:
            raise ValueError("StoryBible is required before publishing to FalkorDB.")
        outline = self.store.load_outline(slug)
        state = self.store.load_state(slug)
        md_path = self.store.export_markdown(slug)
        md_content = md_path.read_text(encoding="utf-8")

        target_world_name = (world_name or f"{brief.title} (Story)").strip()
        self.graph.ensure_indexes()
        world_id = self.graph.upsert_world(
            target_world_name,
            origin="generated",
            genre=bible.genre,
            tone=bible.tone or brief.tone,
            summary=bible.premise,
            magic_or_tech_rules=bible.world_rules,
            core_conflicts=bible.themes,
        )

        content_hash = hashlib.sha256(md_content.encode("utf-8")).hexdigest()
        source_id = f"story_{brief.slug}"
        doc = LoadedDocument(
            source_id=source_id,
            title=brief.title,
            source_type="file",
            location=str(md_path),
            content=md_content,
            content_hash=content_hash,
            world_name=target_world_name,
        )
        scene_count = len(outline.all_scenes()) if outline else 1
        self.graph.upsert_source(doc, max(1, scene_count))
        self.graph.link_source_to_world(source_id, world_id)

        # Create fresh isolated nodes strictly inside this generated World
        char_id_map: dict[str, str] = {}
        for ch in bible.cast:
            live = state.character_states.get(ch.name) if state else None
            ext_char = ExtractedCharacter(
                name=ch.name,
                summary=ch.adapted_background,
                traits=ch.traits,
                flaws=ch.flaws,
                goals=live.active_goals if (live and live.active_goals) else ch.goals,
                behavioral_tendencies=ch.behavioral_tendencies,
                voice_style=ch.voice_style,
                status=live.status if live else "active",
            )
            cid = self.graph.upsert_character(ext_char)
            self.graph.link_entity_to_source("Character", cid, source_id, 0)
            self.graph.link_entity_to_world("Character", cid, world_id)
            char_id_map[ch.name.lower()] = cid

        org_ids: list[str] = []
        for org_name in bible.organizations:
            ext_org = ExtractedOrganization(name=org_name)
            oid = self.graph.upsert_organization(ext_org)
            self.graph.link_entity_to_source("Organization", oid, source_id, 0)
            self.graph.link_entity_to_world("Organization", oid, world_id)
            org_ids.append(oid)

        loc_id_map: dict[str, str] = {}
        for loc in bible.locations:
            ext_loc = ExtractedLocation(
                name=loc.name,
                location_type=loc.location_type,
                atmosphere=loc.atmosphere,
                summary=loc.summary,
            )
            lid = self.graph.upsert_location(ext_loc)
            self.graph.link_entity_to_source("Location", lid, source_id, 0)
            self.graph.link_entity_to_world("Location", lid, world_id)
            loc_id_map[loc.name.lower()] = lid

        event_ids: list[str] = []
        for ev in bible.adapted_events:
            ext_ev = ExtractedEvent(
                name=ev.name,
                summary=ev.adapted_summary,
                stakes=ev.stakes,
            )
            ev_id = self.graph.upsert_event(ext_ev)
            self.graph.link_entity_to_source("Event", ev_id, source_id, 0)
            self.graph.link_entity_to_world("Event", ev_id, world_id)
            for pname in ev.involved_characters:
                cid = char_id_map.get(pname.lower())
                if cid:
                    self.graph.link_participant_to_event("Character", cid, ev_id, "participant", source_id)
            event_ids.append(ev_id)

        # Record completed scenes as story events if outline exists
        if outline and state:
            prev_ev_id: str | None = None
            for sc in outline.all_scenes():
                sc_summary = state.scene_summaries.get(sc.scene_id)
                if not sc_summary:
                    continue
                ext_sc = ExtractedEvent(
                    name=f"{sc.scene_id}: {sc.title}",
                    summary=sc_summary,
                    stakes=sc.conflict,
                )
                sc_ev_id = self.graph.upsert_event(ext_sc)
                self.graph.link_entity_to_source("Event", sc_ev_id, source_id, sc.chapter_number)
                self.graph.link_entity_to_world("Event", sc_ev_id, world_id)
                if prev_ev_id:
                    self.graph.link_event_causality(
                        prev_ev_id, sc_ev_id, relation="LEADS_TO", source_id=source_id
                    )
                prev_ev_id = sc_ev_id
                lid = loc_id_map.get(sc.location.lower())
                if lid:
                    self.graph.link_event_to_location(sc_ev_id, lid, source_id)
                for pname in sc.present_characters:
                    cid = char_id_map.get(pname.lower())
                    if cid:
                        self.graph.link_participant_to_event("Character", cid, sc_ev_id, "participant", source_id)
                event_ids.append(sc_ev_id)

        # Link cast relationships mentioned in starting/updated relationships when both names match
        rel_notes = list(bible.initial_relationships) + (
            list(state.relationship_updates) if state else []
        )
        rels_created = 0
        cast_names = [(c.name, char_id_map[c.name.lower()]) for c in bible.cast if c.name.lower() in char_id_map]
        for note in rel_notes:
            note_low = note.lower()
            matched = [(n, cid) for n, cid in cast_names if n.lower() in note_low]
            if len(matched) >= 2:
                src_n, src_id = matched[0]
                tgt_n, tgt_id = matched[1]
                self.graph.upsert_story_relationship(
                    source_id=src_id,
                    source_label="Character",
                    target_id=tgt_id,
                    target_label="Character",
                    rel=ExtractedRelationship(
                        source_name=src_n,
                        target_name=tgt_n,
                        relationship_type="STORY_LINK",
                        description=note[:240],
                    ),
                    doc_source_id=source_id,
                )
                rels_created += 1

        # Refresh search index for this new generated World
        search_idx = HybridSearchIndex(self.settings.embedding_db, self.settings.embedding_model)
        embed_llm = OllamaOpenAIClient(self.settings)
        search_idx.index_graph(self.graph, embed_llm, world_id=world_id)

        return {
            "world_id": world_id,
            "world_name": target_world_name,
            "origin": "generated",
            "source_id": source_id,
            "characters_published": len(char_id_map),
            "organizations_published": len(org_ids),
            "locations_published": len(loc_id_map),
            "events_published": len(event_ids),
            "relationships_published": rels_created,
        }
