"""FastAPI TestClient tests for the Autonomous Agent Mission Console endpoints & SSE stream."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from comprehender.agent.store import AgentRunStore
from comprehender.config import Settings
from comprehender.story.project import StoryProjectStore
from comprehender.studio.server import create_studio_app
from tests.test_agent_storyteller import FakeAgentStoryLLM
from tests.test_story_engine import FakeStoryGraph


def _wait_for_status(
    client: TestClient, run_id: str, targets: set[str], timeout: float = 5.0
) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/agent/runs/{run_id}").json()
        last = res["run"]
        if last["status"] in targets:
            return res
        time.sleep(0.03)
    raise AssertionError(f"Run {run_id} did not reach {targets}; last={last}")


def test_studio_agent_endpoints_supervised_flow_and_sse(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        stories_dir=tmp_path / "stories",
        embedding_db=tmp_path / "embeddings.db",
        agent_db=tmp_path / "agent_runs.db",
        embedding_model="",
    )
    graph = FakeStoryGraph()
    llm = FakeAgentStoryLLM(critic_scores=[5])
    proj_store = StoryProjectStore(settings.stories_dir)
    run_store = AgentRunStore(settings.agent_db, settings.stories_dir)

    app = create_studio_app(
        settings,
        graph=graph,  # type: ignore[arg-type]
        story_llm=llm,
        embed_llm=None,
        store=proj_store,
        run_store=run_store,
    )
    client = TestClient(app)

    # Verify Tab 5 UI exists in index.html
    html = client.get("/").text
    assert "5. Agent Mission Console" in html
    assert "btnLaunchMission" in html

    # Create Story Brief first
    assert (
        client.post(
            "/api/stories",
            json={
                "slug": "mission-one",
                "title": "Mission One",
                "format": "short_story",
                "primary_world_id": "wrl_cloudspire",
                "primary_world_name": "Cloudspire",
                "characters": [
                    {
                        "entity_id": "chr_elena",
                        "name": "Captain Elena Vance",
                        "role_in_story": "protagonist",
                    }
                ],
                "events": [
                    {
                        "entity_id": "evt_blockade",
                        "name": "The Aether Blockade",
                        "placement_hint": "inciting_incident",
                    }
                ],
                "storyline": "Elena breaks the Aether Blockade.",
            },
        ).status_code
        == 200
    )

    # Start supervised autonomous run (only gating at bible)
    start_resp = client.post(
        "/api/agent/runs",
        json={
            "slug": "mission-one",
            "mode": "supervised",
            "tool_mode": "json",
            "gates": ["bible"],
            "export_formats": ["md"],
            "allow_publish": False,
            "run_research": True,
        },
    )
    assert start_resp.status_code == 200
    run_id = start_resp.json()["run"]["run_id"]

    # Wait until paused at 'bible' approval gate
    paused = _wait_for_status(client, run_id, {"waiting_approval"})
    assert paused["run"]["pending_gate"]["gate_kind"] == "bible"
    assert len(paused["trace"]) >= 3

    # SSE stream replays persisted events and closes with run_snapshot while waiting
    sse_resp = client.get(f"/api/agent/runs/{run_id}/stream")
    assert sse_resp.status_code == 200
    assert "event: gate_waiting" in sse_resp.text
    assert "event: run_snapshot" in sse_resp.text

    # Approve gate -> runs outline, drafting, critique (5/5), export -> completes!
    dec_resp = client.post(
        f"/api/agent/runs/{run_id}/decision",
        json={"action": "approve", "feedback": ""},
    )
    assert dec_resp.status_code == 200

    done = _wait_for_status(client, run_id, {"completed", "failed"})
    assert done["run"]["status"] == "completed"
    assert done["run"]["usage"]["scenes_drafted"] == 1
    assert len(done["run"]["exports"]) == 1

    # List endpoint includes the completed run
    listed = client.get("/api/agent/runs", params={"slug": "mission-one"}).json()["runs"]
    assert len(listed) == 1
    assert listed[0]["run_id"] == run_id
