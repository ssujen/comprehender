"""Tests for Pydantic schemas, normalization, and JSON extraction helpers."""

from comprehender.llm import extract_json_payload
from comprehender.models import (
    ExtractedCharacter,
    ExtractedRelationship,
    dedupe_strings,
    normalize_name,
    sanitize_rel_type,
)


def test_normalize_name() -> None:
    assert normalize_name("  Elizabeth, Bennet! ") == "elizabeth bennet"
    assert normalize_name("East-India_Company") == "east india company"


def test_sanitize_rel_type() -> None:
    assert sanitize_rel_type("secretly mentors") == "SECRETLY_MENTORS"
    assert sanitize_rel_type("Rivals-With!") == "RIVALS_WITH"
    assert sanitize_rel_type("1st_ally") == "REL_1ST_ALLY"
    assert sanitize_rel_type("   ") == "RELATES_TO"
    # Reserved structural edge labels must not collide
    assert sanitize_rel_type("HAS_SOCIETY_TYPE") == "RELATES_TO"
    assert sanitize_rel_type("MENTIONED_IN") == "RELATES_TO"


def test_dedupe_strings_preserves_first_casing() -> None:
    assert dedupe_strings(["Bold", "bold", "Cunning", "  ", "BOLD"]) == ["Bold", "Cunning"]


def test_relationship_validators_clamp_and_normalize() -> None:
    rel = ExtractedRelationship(
        source_name="Alice",
        source_type="person",  # type: ignore[arg-type]
        target_name="Guild",
        target_type="organization",  # type: ignore[arg-type]
        relationship_type="betrays",
        strength=99,
        sentiment="very hostile",  # type: ignore[arg-type]
        status="former ally",  # type: ignore[arg-type]
    )
    assert rel.source_type == "Character"
    assert rel.target_type == "Organization"
    assert rel.strength == 5
    assert rel.sentiment == "negative"
    assert rel.status == "past"


def test_character_list_validators_accept_strings() -> None:
    ch = ExtractedCharacter(name="Paul", aliases="Muad'Dib", traits=["brave", "Brave"])  # type: ignore[arg-type]
    assert ch.aliases == ["Muad'Dib"]
    assert ch.traits == ["brave"]


def test_extract_json_payload_handles_fences_and_preamble() -> None:
    fenced = 'Sure, here is the JSON:\n```json\n{"characters": []}\n```\nHope that helps!'
    assert extract_json_payload(fenced) == '{"characters": []}'
    plain = 'Prefix text {"a": 1, "b": {"c": 2}} trailing'
    assert extract_json_payload(plain) == '{"a": 1, "b": {"c": 2}}'
