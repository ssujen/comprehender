"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Comprehender."""

    model_config = SettingsConfigDict(
        env_prefix="COMPREHENDER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local Ollama (OpenAI-compatible or native /api/chat) LLM configuration
    llm_base_url: str = Field(default="http://localhost:11434/v1")
    llm_api_key: str = Field(default="ollama")
    llm_model: str = Field(default="gemma4:e4b")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout: float = Field(default=180.0, gt=0.0)
    llm_max_retries: int = Field(default=3, ge=1, le=10)
    llm_num_ctx: int = Field(default=16384, ge=2048, le=131072)
    llm_max_tokens: int = Field(default=4096, ge=256, le=32768)
    llm_think: bool = Field(default=False)

    # FalkorDB connection configuration
    falkordb_host: str = Field(default="localhost")
    falkordb_port: int = Field(default=6379, ge=1, le=65535)
    falkordb_password: str | None = Field(default=None)
    falkordb_graph: str = Field(default="comprehender")

    # Chunking and checkpointing (tuned for Gemma 4 E4B)
    chunk_words: int = Field(default=1600, ge=200, le=12000)
    chunk_overlap_words: int = Field(default=150, ge=0, le=2000)
    checkpoint_db: Path = Field(default=Path("data/checkpoints.db"))
    output_language: str = Field(default="auto")

    # Video watch settings (YouTube / local video multimodal analysis)
    watch_cache_dir: Path = Field(default=Path("data/watch_cache"))
    watch_window_seconds: int = Field(default=240, ge=30, le=1800)
    watch_frames_per_window: int = Field(default=2, ge=1, le=8)
    watch_video_max_height: int = Field(default=720, ge=240, le=1080)

    # Entity resolution
    fuzzy_match_threshold: float = Field(default=78.0, ge=0.0, le=100.0)
    fuzzy_candidate_limit: int = Field(default=5, ge=1, le=20)

    # Storyteller Agent LLM profile (inherits from main LLM settings when unset)
    story_llm_base_url: str | None = Field(default=None)
    story_llm_api_key: str | None = Field(default=None)
    story_llm_model: str | None = Field(default=None)
    story_llm_temperature: float = Field(default=0.75, ge=0.0, le=2.0)
    story_llm_max_tokens: int = Field(default=8192, ge=256, le=65536)
    story_llm_num_ctx: int = Field(default=32768, ge=2048, le=131072)
    story_llm_think: bool = Field(default=False)

    # Hybrid Search Embeddings (local Ollama /api/embed or OpenAI-compatible; optional with fuzzy fallback)
    embedding_base_url: str | None = Field(default=None)
    embedding_model: str = Field(default="nomic-embed-text")
    embedding_db: Path = Field(default=Path("data/embeddings.db"))

    # Story Projects & Local Web Studio
    stories_dir: Path = Field(default=Path("data/stories"))
    studio_host: str = Field(default="127.0.0.1")
    studio_port: int = Field(default=8765, ge=1, le=65535)

    # Autonomous Storyteller Agent runtime settings
    agent_tool_mode: Literal["auto", "native", "json"] = Field(default="auto")
    agent_critic_min_score: int = Field(default=4, ge=1, le=5)
    agent_max_revisions_per_scene: int = Field(default=2, ge=0, le=5)
    agent_max_steps_per_run: int = Field(default=80, ge=5, le=500)
    agent_tool_result_max_chars: int = Field(default=4000, ge=500, le=32000)
    agent_db: Path = Field(default=Path("data/agent_runs.db"))

    @property
    def effective_password(self) -> str | None:
        """Return None when password is unset or blank."""
        if self.falkordb_password is None or self.falkordb_password.strip() == "":
            return None
        return self.falkordb_password

    def for_story_llm(
        self,
        *,
        model_override: str | None = None,
        temperature_override: float | None = None,
    ) -> Settings:
        """Return a Settings view configured for the Storyteller Agent LLM."""
        base_url = (
            self.story_llm_base_url.strip()
            if self.story_llm_base_url and self.story_llm_base_url.strip()
            else self.llm_base_url
        )
        if self.story_llm_api_key and self.story_llm_api_key.strip():
            api_key = self.story_llm_api_key.strip()
        elif "aiplatform.googleapis.com" in base_url.lower():
            api_key = "adc"
        else:
            api_key = self.llm_api_key
        model = (
            (model_override or "").strip()
            or (self.story_llm_model.strip() if self.story_llm_model and self.story_llm_model.strip() else "")
            or self.llm_model
        )
        temp = temperature_override if temperature_override is not None else self.story_llm_temperature
        return self.model_copy(
            update={
                "llm_base_url": base_url,
                "llm_api_key": api_key,
                "llm_model": model,
                "llm_temperature": temp,
                "llm_max_tokens": self.story_llm_max_tokens,
                "llm_num_ctx": self.story_llm_num_ctx,
                "llm_think": self.story_llm_think,
            }
        )
