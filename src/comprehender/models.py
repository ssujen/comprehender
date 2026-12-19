"""Pydantic data models and normalization helpers for extraction and graph storage."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

STRUCTURAL_EDGE_TYPES = frozenset(
    {
        "HAS_SOCIETY_TYPE",
        "GROUPED_AS",
        "MENTIONED_IN",
        "PARTICIPATED_IN",
        "OCCURRED_AT",
        "LOCATED_IN",
        "BELONGS_TO_WORLD",
        "LEADS_TO",
        "TRIGGERED_BY",
    }
)

EntityKind = Literal["Character", "Organization"]
SentimentKind = Literal["positive", "negative", "ambivalent", "neutral"]
RelationStatusKind = Literal["active", "past", "shifting", "secret"]


def normalize_name(name: str) -> str:
    """Normalize an entity or taxonomy name for matching and deduplication."""
    cleaned = re.sub(r"[^\w\s-]", " ", name.strip().lower())
    cleaned = re.sub(r"[\s_-]+", " ", cleaned).strip()
    return cleaned


def sanitize_rel_type(rel_type: str) -> str:
    """Convert an emergent relationship phrase into a safe Cypher UPPER_SNAKE_CASE label."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", rel_type.strip()).strip("_").upper()
    if not cleaned:
        return "RELATES_TO"
    if cleaned[0].isdigit():
        cleaned = f"REL_{cleaned}"
    cleaned = cleaned[:48].rstrip("_")
    if not cleaned or cleaned in STRUCTURAL_EDGE_TYPES:
        return "RELATES_TO"
    return cleaned


def dedupe_strings(items: list[str]) -> list[str]:
    """Deduplicate strings case-insensitively while preserving first-seen casing and order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        key = normalize_name(item)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


# ---------------------------------------------------------------------------
# Document & Chunk models
# ---------------------------------------------------------------------------


class LoadedDocument(BaseModel):
    """A normalized source document ready for chunking and ingestion."""

    source_id: str
    title: str
    source_type: Literal["file", "url", "video"]
    location: str
    content: str
    content_hash: str
    world_name: str | None = None


class TextChunk(BaseModel):
    """A single overlapping chunk of a document."""

    index: int
    total_chunks: int
    text: str
    word_count: int
    char_start: int
    char_end: int


# ---------------------------------------------------------------------------
# Stage A: Cast & Organizations
# ---------------------------------------------------------------------------


class ExtractedCharacter(BaseModel):
    """Character/person extracted from a chunk."""

    name: str = Field(description="Most complete canonical name of the character in this passage.")
    aliases: list[str] = Field(
        default_factory=list,
        description="Nicknames, titles, surnames, or alternate references used in the text.",
    )
    summary: str = Field(
        default="",
        description="1-3 sentence summary of who this character is and what they do in this passage.",
    )
    traits: list[str] = Field(
        default_factory=list,
        description="Notable personality traits, temperament, or defining qualities.",
    )
    goals: list[str] = Field(
        default_factory=list,
        description="Explicit or implied motivations, desires, or objectives.",
    )
    behavioral_tendencies: list[str] = Field(
        default_factory=list,
        description="Observable habits, decision-making patterns, or how they react under pressure.",
    )
    flaws: list[str] = Field(
        default_factory=list,
        description="Weaknesses, blind spots, vices, or recurring vulnerabilities.",
    )
    voice_style: str = Field(
        default="",
        description="Distinctive speech mannerisms, cadence, formality, or dialogue style if evident.",
    )
    arc_notes: str = Field(
        default="",
        description="Notable growth, turning points, or inner conflict shown in this passage.",
    )
    status: str = Field(
        default="unknown",
        description="Current narrative status if known (e.g., alive, deceased, exiled, rising, unknown).",
    )

    @field_validator("aliases", "traits", "goals", "behavioral_tendencies", "flaws", mode="before")
    @classmethod
    def _clean_list(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class ExtractedOrganization(BaseModel):
    """Organization, faction, family house, company, or institution extracted from a chunk."""

    name: str = Field(description="Canonical name of the organization or faction.")
    aliases: list[str] = Field(default_factory=list)
    org_type: str = Field(
        default="organization",
        description="Kind of group (e.g., government, corporation, guild, family, cult, military, faction).",
    )
    summary: str = Field(default="")
    goals: list[str] = Field(default_factory=list)
    structure: str = Field(
        default="",
        description="Leadership hierarchy, membership model, or operating style if mentioned.",
    )

    @field_validator("aliases", "goals", mode="before")
    @classmethod
    def _clean_list(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class CastExtractionResult(BaseModel):
    """Stage A structured output."""

    characters: list[ExtractedCharacter] = Field(default_factory=list)
    organizations: list[ExtractedOrganization] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage B: Emergent Prototypical Story Relationships
# ---------------------------------------------------------------------------


class ExtractedRelationship(BaseModel):
    """Prototypical story-making relationship between two characters or organizations."""

    source_name: str
    source_type: EntityKind = "Character"
    target_name: str
    target_type: EntityKind = "Character"
    relationship_type: str = Field(
        description=(
            "Prototypical story-making relationship label in UPPER_SNAKE_CASE "
            "(e.g., MENTORS, RIVALS_WITH, ALLIES_WITH, BETRAYS, LEADS, MEMBER_OF, FAMILY_OF, LOVES, MANIPULATES)."
        )
    )
    description: str = Field(default="")
    strength: int = Field(default=3, ge=1, le=5)
    sentiment: SentimentKind = "neutral"
    status: RelationStatusKind = "active"
    evidence_quote: str = Field(
        default="",
        description="Short verbatim or near-verbatim snippet (<= 25 words) supporting this relationship.",
    )

    @field_validator("strength", mode="before")
    @classmethod
    def _clamp_strength(cls, v: object) -> int:
        try:
            num = round(float(v))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 3
        return max(1, min(5, num))

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize_sentiment(cls, v: object) -> str:
        val = str(v or "neutral").strip().lower()
        if val in {"positive", "negative", "ambivalent", "neutral"}:
            return val
        if "pos" in val or "warm" in val or "loyal" in val:
            return "positive"
        if "neg" in val or "hostil" in val or "antag" in val:
            return "negative"
        if "mix" in val or "ambiv" in val or "complex" in val:
            return "ambivalent"
        return "neutral"

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, v: object) -> str:
        val = str(v or "active").strip().lower()
        if val in {"active", "past", "shifting", "secret"}:
            return val
        if "past" in val or "former" in val or "ended" in val:
            return "past"
        if "secret" in val or "hidden" in val or "covert" in val:
            return "secret"
        if "shift" in val or "chang" in val or "strained" in val:
            return "shifting"
        return "active"

    @field_validator("source_type", "target_type", mode="before")
    @classmethod
    def _normalize_entity_kind(cls, v: object) -> str:
        val = str(v or "Character").strip().lower()
        if "org" in val or "faction" in val or "group" in val or "company" in val:
            return "Organization"
        return "Character"


class RelationshipExtractionResult(BaseModel):
    """Stage B structured output."""

    relationships: list[ExtractedRelationship] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage C: World, Locations & Events
# ---------------------------------------------------------------------------


class ExtractedLocation(BaseModel):
    """Place, city, region, institution building, or realm."""

    name: str
    aliases: list[str] = Field(default_factory=list)
    location_type: str = Field(default="place")
    summary: str = Field(default="")
    atmosphere: str = Field(default="")

    @field_validator("aliases", mode="before")
    @classmethod
    def _clean_aliases(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class EventParticipant(BaseModel):
    """Participant in a narrative or real-world event."""

    name: str
    entity_type: EntityKind = "Character"
    role: str = Field(default="participant")

    @field_validator("entity_type", mode="before")
    @classmethod
    def _normalize_kind(cls, v: object) -> str:
        val = str(v or "Character").strip().lower()
        return "Organization" if "org" in val else "Character"


class ExtractedEvent(BaseModel):
    """Significant plot beat, historical milestone, or incident."""

    name: str
    summary: str = Field(default="")
    timeframe: str = Field(default="")
    significance: str = Field(default="")
    conflict_type: str = Field(
        default="",
        description="Core dramatic tension (e.g., betrayal, siege, heist, duel, political_coup, discovery, mystery).",
    )
    stakes: str = Field(
        default="",
        description="What is at risk or what changes if the event succeeds or fails.",
    )
    causes: list[str] = Field(
        default_factory=list,
        description="Triggers or prior conditions that caused this event.",
    )
    consequences: list[str] = Field(
        default_factory=list,
        description="Immediate fallout or long-term effects of this event.",
    )
    location_name: str | None = Field(default=None)
    participants: list[EventParticipant] = Field(default_factory=list)

    @field_validator("causes", "consequences", mode="before")
    @classmethod
    def _clean_event_lists(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class EventCausalLink(BaseModel):
    """Causal link connecting two events (e.g., Event A leads to Event B)."""

    source_event: str
    target_event: str
    relation: Literal["LEADS_TO", "TRIGGERED_BY"] = "LEADS_TO"
    explanation: str = Field(default="")

    @field_validator("relation", mode="before")
    @classmethod
    def _normalize_relation(cls, v: object) -> str:
        val = str(v or "LEADS_TO").strip().upper().replace(" ", "_")
        if "TRIGGER" in val or "CAUSED_BY" in val:
            return "TRIGGERED_BY"
        return "LEADS_TO"


class ExtractedWorldElement(BaseModel):
    """Social rule, cultural norm, belief system, technology/magic, era, or theme."""

    name: str
    category: str = Field(
        default="theme",
        description="e.g., norm, rule, institution, belief, technology, economy, era, theme.",
    )
    summary: str = Field(default="")


class EntityLocationLink(BaseModel):
    """Link placing a character or organization at a location."""

    entity_name: str
    entity_type: EntityKind = "Character"
    location_name: str

    @field_validator("entity_type", mode="before")
    @classmethod
    def _normalize_kind(cls, v: object) -> str:
        val = str(v or "Character").strip().lower()
        return "Organization" if "org" in val else "Character"


class WorldExtractionResult(BaseModel):
    """Stage C structured output."""

    locations: list[ExtractedLocation] = Field(default_factory=list)
    events: list[ExtractedEvent] = Field(default_factory=list)
    world_elements: list[ExtractedWorldElement] = Field(default_factory=list)
    entity_locations: list[EntityLocationLink] = Field(default_factory=list)
    event_links: list[EventCausalLink] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage D: Emergent Society Type -> Archetype Classification
# ---------------------------------------------------------------------------


class CharacterClassification(BaseModel):
    """Emergent human society type and archetype assigned to a character."""

    character_name: str
    society_type: str = Field(
        description="Prototypical human society role/type (e.g., Monarch, Scholar, Whistleblower, Merchant)."
    )
    society_type_description: str = Field(default="")
    archetype: str = Field(
        description="Broader prototypical archetype grouping the society type (e.g., Ruler, Sage, Rebel, Trickster)."
    )
    archetype_description: str = Field(default="")
    is_primary: bool = Field(default=True)
    rationale: str = Field(default="")


class ClassificationResult(BaseModel):
    """Stage D structured output."""

    classifications: list[CharacterClassification] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Resolution, Summarization, and Consolidation Models
# ---------------------------------------------------------------------------


class DisambiguationDecision(BaseModel):
    """LLM decision on whether a mention matches an existing FalkorDB node."""

    same_entity: bool = False
    matched_id: str | None = None
    canonical_name: str | None = None
    reason: str = ""


class CharacterSummaryOutput(BaseModel):
    """Synthesized character dossier."""

    summary: str
    archetype_profile: str
    behavioral_profile: str
    key_relationships_overview: str


class WorldSummaryOutput(BaseModel):
    """Synthesized world/setting overview."""

    overview: str
    society_and_power: str
    locations_and_atmosphere: str
    key_events_and_tensions: str
    themes_and_rules: str
    genre: str = Field(default="", description="Primary genre(s) of this world (e.g., dark fantasy, noir sci-fi).")
    tone: str = Field(default="", description="Overall mood/tone (e.g., grim, whimsical, political thriller).")
    magic_or_tech_rules: list[str] = Field(
        default_factory=list,
        description="Key governing rules of magic, technology, or social constraints in this world.",
    )
    core_conflicts: list[str] = Field(
        default_factory=list,
        description="Central unresolved tensions or faction struggles in this world.",
    )

    @field_validator("magic_or_tech_rules", "core_conflicts", mode="before")
    @classmethod
    def _clean_world_lists(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class ConsolidationGroup(BaseModel):
    """Group of near-duplicate names proposed for merging."""

    canonical_name: str
    duplicates: list[str] = Field(default_factory=list)
    reason: str = ""


class ConsolidationResult(BaseModel):
    """LLM consolidation proposal for emergent entities or taxonomy labels."""

    groups: list[ConsolidationGroup] = Field(default_factory=list)


class VisualSceneNotes(BaseModel):
    """Structured visual observations extracted from sampled video keyframes."""

    scene_summary: str = Field(
        default="",
        description="Concise description of what is visually happening across the sampled frames.",
    )
    characters_visible: list[str] = Field(
        default_factory=list,
        description="Visual appearance, attire, expressions, or distinguishing details of visible characters.",
    )
    setting_and_atmosphere: str = Field(
        default="",
        description="Visual environment, architecture, lighting, creatures, or mood shown on screen.",
    )
    visible_text: list[str] = Field(
        default_factory=list,
        description="Any legible on-screen dialogue boxes, speech bubbles, titles, or burned-in subtitles (excluding channel watermarks).",
    )

    @field_validator("characters_visible", "visible_text", mode="before")
    @classmethod
    def _clean_visual_lists(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return dedupe_strings([v])
        if isinstance(v, list):
            return dedupe_strings([str(x) for x in v])
        return []


class ChunkExtraction(BaseModel):
    """Combined 4-stage extraction output for a single chunk."""

    chunk_index: int
    cast: CastExtractionResult = Field(default_factory=CastExtractionResult)
    relationships: RelationshipExtractionResult = Field(
        default_factory=RelationshipExtractionResult
    )
    world: WorldExtractionResult = Field(default_factory=WorldExtractionResult)
    classifications: ClassificationResult = Field(default_factory=ClassificationResult)
