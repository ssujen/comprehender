"""FastAPI backend for Comprehender Story Studio (REST + SSE streaming)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from comprehender.config import Settings
from comprehender.graph import FalkorGraphStore
from comprehender.llm import OllamaOpenAIClient, StoryLLM
from comprehender.search import HybridSearchIndex
from comprehender.story.models import StoryBible, StoryBrief, StoryOutline, slugify
from comprehender.story.project import StoryOrchestrator, StoryProjectStore

STATIC_DIR = Path(__file__).parent / "static"


class FeedbackRequest(BaseModel):
    feedback: str = Field(min_length=1)


class InjectEntityRequest(BaseModel):
    entity_label: Literal["Character", "Event", "Location"]
    entity_ref: str = Field(min_length=1)
    integration_note: str = ""


class PublishStoryRequest(BaseModel):
    world_name: str | None = None


def _sse_stream(events: Iterator[dict[str, Any]]) -> Iterator[str]:
    try:
        for item in events:
            ev_name = item.get("event", "message")
            payload = json.dumps(item.get("data", {}), ensure_ascii=False)
            yield f"event: {ev_name}\ndata: {payload}\n\n"
    except Exception as exc:  # noqa: BLE001
        err = json.dumps({"error": str(exc)}, ensure_ascii=False)
        yield f"event: error\ndata: {err}\n\n"


def create_studio_app(
    settings: Settings | None = None,
    *,
    graph: FalkorGraphStore | None = None,
    story_llm: StoryLLM | None = None,
    embed_llm: Any | None = None,
    store: StoryProjectStore | None = None,
) -> FastAPI:
    """Create the FastAPI app for `comprehender studio` with injectable dependencies."""
    cfg = settings or Settings()
    db = graph or FalkorGraphStore(cfg)
    proj_store = store or StoryProjectStore(cfg.stories_dir)
    search_index = HybridSearchIndex(cfg.embedding_db, cfg.embedding_model)
    emb_client = embed_llm if embed_llm is not None else OllamaOpenAIClient(cfg)
    orchestrator = StoryOrchestrator(
        cfg,
        graph=db,
        story_llm=story_llm,
        store=proj_store,
    )

    app = FastAPI(title="Comprehender Story Studio", version="0.2.0")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Studio UI assets not found.")
        return FileResponse(index_path)

    # -----------------------------------------------------------------------
    # Stories Database Browse, Search & Health Endpoints
    # -----------------------------------------------------------------------

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        db_ok, db_msg = db.check_health()
        llm_ok, llm_msg = orchestrator.llm.check_health()
        stats = db.get_stats() if db_ok else {}
        return {
            "falkordb": {"ok": db_ok, "message": db_msg},
            "story_llm": {
                "ok": llm_ok,
                "message": llm_msg,
                "model": orchestrator.story_settings.llm_model,
            },
            "stats": stats,
            "embeddings_cached": search_index.store.count(cfg.embedding_model)
            if cfg.embedding_model
            else 0,
        }

    @app.get("/api/worlds")
    def api_worlds(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        try:
            worlds = db.list_nodes("worlds", limit=limit)
            return {"worlds": worlds}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/worlds/{world_id}")
    def api_world_detail(world_id: str) -> dict[str, Any]:
        w = db.find_world(world_id)
        if not w:
            raise HTTPException(status_code=404, detail=f"World not found: {world_id}")
        return db.get_world_snapshot(world_id=str(w["id"]))

    @app.get("/api/taxonomy")
    def api_taxonomy() -> dict[str, Any]:
        try:
            return db.list_existing_taxonomy(limit=200)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/search")
    def api_search(
        q: str = Query(default=""),
        kind: str | None = Query(default=None),
        world_id: str | None = Query(default=None),
        archetype: str | None = Query(default=None),
        society_type: str | None = Query(default=None),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        labels = [k.strip() for k in kind.split(",") if k.strip()] if kind else None
        try:
            hits = search_index.search(
                db,
                q,
                llm=emb_client,
                labels=labels,
                world_id=world_id or None,
                archetype=archetype or None,
                society_type=society_type or None,
                limit=limit,
            )
            return {"hits": [h.to_dict() for h in hits], "total": len(hits)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/entities/{label}/{entity_id}")
    def api_entity_detail(label: str, entity_id: str) -> dict[str, Any]:
        try:
            detail = db.get_entity_detail(label, entity_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if detail is None:
            raise HTTPException(status_code=404, detail=f"{label} not found: {entity_id}")
        return detail

    @app.post("/api/reindex")
    def api_reindex() -> dict[str, Any]:
        migrated = db.ensure_default_world_migration()
        idx_stats = search_index.index_graph(db, emb_client)
        return {"migrated_nodes": migrated, **idx_stats}

    # -----------------------------------------------------------------------
    # Story Projects & Multi-Stage Storyteller Agent Endpoints
    # -----------------------------------------------------------------------

    @app.get("/api/stories")
    def api_list_stories() -> dict[str, Any]:
        return {"stories": proj_store.list_projects()}

    @app.post("/api/stories")
    def api_create_story(brief: StoryBrief) -> dict[str, Any]:
        if not brief.slug.strip():
            brief.slug = slugify(brief.title)
        saved = orchestrator.create_or_update_brief(brief)
        return {"brief": saved.model_dump()}

    @app.get("/api/stories/{slug}")
    def api_get_story(slug: str) -> dict[str, Any]:
        try:
            return proj_store.load_full_project(slug)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/stories/{slug}/brief")
    def api_update_brief(slug: str, brief: StoryBrief) -> dict[str, Any]:
        brief.slug = slugify(slug)
        saved = orchestrator.create_or_update_brief(brief)
        return {"brief": saved.model_dump()}

    @app.post("/api/stories/{slug}/harmonize")
    def api_harmonize(slug: str) -> dict[str, Any]:
        try:
            bible = orchestrator.harmonize(slug)
            state = proj_store.load_state(slug)
            return {
                "bible": bible.model_dump(),
                "state": state.model_dump() if state else None,
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.put("/api/stories/{slug}/bible")
    def api_save_bible(slug: str, bible: StoryBible) -> dict[str, Any]:
        if not proj_store.exists(slug):
            raise HTTPException(status_code=404, detail=f"Story not found: {slug}")
        proj_store.save_bible(slug, bible)
        return {"bible": bible.model_dump()}

    @app.post("/api/stories/{slug}/outline")
    def api_generate_outline(slug: str) -> dict[str, Any]:
        try:
            outline = orchestrator.generate_outline(slug)
            return {"outline": outline.model_dump()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/stories/{slug}/outline/revise")
    def api_revise_outline(slug: str, req: FeedbackRequest) -> dict[str, Any]:
        try:
            outline = orchestrator.revise_outline(slug, req.feedback)
            return {"outline": outline.model_dump()}
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.put("/api/stories/{slug}/outline")
    def api_save_outline(slug: str, outline: StoryOutline) -> dict[str, Any]:
        if not proj_store.exists(slug):
            raise HTTPException(status_code=404, detail=f"Story not found: {slug}")
        proj_store.save_outline(slug, outline)
        return {"outline": outline.model_dump()}

    @app.post("/api/stories/{slug}/scenes/{scene_id}/behavior")
    def api_predict_behavior(slug: str, scene_id: str) -> dict[str, Any]:
        try:
            beh = orchestrator.predict_behavior(slug, scene_id)
            return {"behavior": beh.model_dump()}
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/stories/{slug}/scenes/{scene_id}/draft")
    def api_draft_scene(slug: str, scene_id: str, stream: bool = Query(default=True)) -> Any:
        if not stream:
            try:
                return orchestrator.draft_scene(slug, scene_id)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return StreamingResponse(
            _sse_stream(orchestrator.stream_draft_scene(slug, scene_id)),
            media_type="text/event-stream",
        )

    @app.post("/api/stories/{slug}/scenes/{scene_id}/critique")
    def api_critique_scene(slug: str, scene_id: str) -> dict[str, Any]:
        try:
            report = orchestrator.critique_scene(slug, scene_id)
            return {"critic": report.model_dump()}
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/stories/{slug}/scenes/{scene_id}/revise")
    def api_revise_scene(
        slug: str,
        scene_id: str,
        req: FeedbackRequest,
        stream: bool = Query(default=True),
    ) -> Any:
        if not stream:
            try:
                return orchestrator.revise_scene(slug, scene_id, req.feedback)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return StreamingResponse(
            _sse_stream(orchestrator.stream_revise_scene(slug, scene_id, req.feedback)),
            media_type="text/event-stream",
        )

    @app.post("/api/stories/{slug}/inject")
    def api_inject_entity(slug: str, req: InjectEntityRequest) -> dict[str, Any]:
        try:
            res = orchestrator.inject_entity(
                slug,
                entity_label=req.entity_label,
                entity_ref=req.entity_ref,
                integration_note=req.integration_note,
            )
            bible = proj_store.load_bible(slug)
            state = proj_store.load_state(slug)
            return {
                "injection": res.model_dump(),
                "bible": bible.model_dump() if bible else None,
                "state": state.model_dump() if state else None,
            }
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/stories/{slug}/export")
    def api_export_story(
        slug: str,
        format: Literal["md", "epub"] = Query(default="md"),
    ) -> FileResponse:
        try:
            if format == "epub":
                out_path = proj_store.export_epub(slug)
                media = "application/epub+zip"
            else:
                out_path = proj_store.export_markdown(slug)
                media = "text/markdown; charset=utf-8"
            return FileResponse(out_path, media_type=media, filename=out_path.name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/stories/{slug}/publish")
    def api_publish_story(slug: str, req: PublishStoryRequest | None = None) -> dict[str, Any]:
        try:
            return orchestrator.publish_to_graph(
                slug,
                world_name=req.world_name if req else None,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app
