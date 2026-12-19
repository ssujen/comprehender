"""CLI tests using Typer's CliRunner."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from comprehender import cli
from tests.test_pipeline import FakePipelineLLM

runner = CliRunner()


def test_cli_ingest_dry_run_writes_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "story.txt"
    sample.write_text(
        "Captain Elena Vance sailed into Cloudspire Port to confront the Aether Guild.",
        encoding="utf-8",
    )
    out_json = tmp_path / "dry_run.json"

    monkeypatch.setattr(cli, "OllamaOpenAIClient", lambda settings: FakePipelineLLM())

    result = runner.invoke(
        cli.app,
        ["ingest", str(sample), "--dry-run", "--output-json", str(out_json)],
    )
    assert result.exit_code == 0, result.output
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["chunks"][0]["cast"]["characters"][0]["name"] == "Captain Elena Vance"
    assert data[0]["chunks"][0]["relationships"]["relationships"][0]["relationship_type"] == "DEFIES"
