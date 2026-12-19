"""FastAPI TestClient integration tests for the local Comprehender Story Studio."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from comprehender.config import Settings
from comprehender.story.project import StoryProjectStore
from comprehender.studio.server import create_studio_app
from tests.test_story_engine import FakeStoryGraph, FakeStoryLLM


def test_studio_api_browse_story_stream_export_and_publish(tmp_path: Path) -> None:
    settings = Settings(
        stories_dir=tmp_path / "stories",
        embedding_db=tmp_path / "embeddings.db",
        embedding_model="",
    )
    graph = FakeStoryGraph()
    llm = FakeStoryLLM()
    store = StoryProjectStore(settings.stories_dir)

    app = create_studio_app(
        settings,
        graph=graph,  # type: ignore[arg-type]
        story_llm=llm,
        embed_llm=None,
        store=store,
    )
    client = TestClient(app)

    # Static UI index serves cleanly
    idx_resp = client.get("/")
    assert idx_resp.status_code == 200
    assert "Comprehender Story Studio" in idx_resp.text

    # Health & Library endpoints
    health = client.get("/api/health").json()
    assert health["falkordb"]["ok"] is True
    assert health["story_llm"]["ok"] is True

    worlds = client.get("/api/worlds").json()["worlds"]
    assert worlds[0]["id"] == "wrl_cloudspire"

    search_hits = client.get("/api/search", params={"q": "Elena", "kind": "Character"}).json()["hits"]
    assert search_hits and search_hits[0]["id"] == "chr_elena"

    # Create Story Brief
    create_resp = client.post(
        "/api/stories",
        json={
            "slug": "skybreaker",
            "title": "Skybreaker",
            "format": "short_story",
            "primary_world_id": "wrl_cloudspire",
            "characters": [{"entity_id": "chr_elena", "name": "Captain Elena Vance", "role_in_story": "protagonist"}],
            "events": [{"entity_id": "evt_blockade", "name": "The Aether Blockade", "placement_hint": "inciting_incident"}],
            "storyline": "Elena defies the blockade.",
        },
    )
    assert create_resp.status_code == 200

    # Harmonize & Outline
    assert client.post("/api/stories/skybreaker/harmonize").status_code == 200
    assert client.post("/api/stories/skybreaker/outline").status_code == 200

    # SSE Streaming Draft
    stream_resp = client.post("/api/stories/skybreaker/scenes/ch01_sc01/draft?stream=true")
    assert stream_resp.status_code == 200
    assert "event: behavior" in stream_resp.text
    assert "event: token" in stream_resp.text
    assert "event: done" in stream_resp.text

    # Critique & Revise (non-stream mode)
    crit = client.post("/api/stories/skybreaker/scenes/ch01_sc01/critique")
    assert crit.status_code == 200
    assert crit.json()["critic"]["in_character_score"] == 5

    rev = client.post(
        "/api/stories/skybreaker/scenes/ch01_sc01/revise?stream=false",
        json={"feedback": "Sharper opening"},
    )
    assert rev.status_code == 200
    assert "brass cipher" in rev.json()["prose"]

    # Inject DB entity mid-story
    inj = client.post(
        "/api/stories/skybreaker/inject",
        json={"entity_label": "Character", "entity_ref": "Inspector Kai", "integration_note": "Rival arrives"},
    )
    assert inj.status_code == 200
    assert len(inj.json()["bible"]["cast"]) == 2

    # Export Markdown & EPUB
    md_resp = client.get("/api/stories/skybreaker/export", params={"format": "md"})
    assert md_resp.status_code == 200
    assert "Skybreaker" in md_resp.text

    epub_resp = client.get("/api/stories/skybreaker/export", params={"format": "epub"})
    assert epub_resp.status_code == 200
    assert len(epub_resp.content) > 200

    # Publish generated story back to FalkorDB
    pub_resp = client.post("/api/stories/skybreaker/publish", json={"world_name": "Skybreaker Sequel World"})
    assert pub_resp.status_code == 200
    assert pub_resp.json()["origin"] == "generated"
