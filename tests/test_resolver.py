"""Tests for rolling cast memory and cross-document entity disambiguation."""

from typing import Any, TypeVar

from pydantic import BaseModel

from comprehender.config import Settings
from comprehender.models import DisambiguationDecision
from comprehender.resolver import EntityResolver

T = TypeVar("T", bound=BaseModel)


class StubGraph:
    def __init__(self, entities: dict[str, list[dict[str, Any]]]) -> None:
        self._entities = entities

    def list_entities_for_resolution(self, label: str) -> list[dict[str, Any]]:
        return list(self._entities.get(label, []))


class StubLLM:
    def __init__(self, decision: DisambiguationDecision) -> None:
        self.decision = decision
        self.calls = 0

    def complete_structured(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        self.calls += 1
        return response_model.model_validate(self.decision.model_dump())

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"


def test_resolver_document_memory_matches_alias_without_llm() -> None:
    llm = StubLLM(DisambiguationDecision(same_entity=False))
    resolver = EntityResolver(llm=llm, settings=Settings(), graph=None, dry_run=True)
    resolver.memory.register("Character", "chr_1", "Elizabeth Bennet", ["Lizzy", "Miss Bennet"])

    eid, canonical = resolver.resolve("Character", "Lizzy")
    assert eid == "chr_1"
    assert canonical == "Elizabeth Bennet"
    assert llm.calls == 0


def test_resolver_auto_merges_exact_multi_word_name() -> None:
    graph = StubGraph(
        {
            "Character": [
                {
                    "id": "chr_42",
                    "name": "Paul Atreides",
                    "normalized_name": "paul atreides",
                    "aliases": ["Muad'Dib"],
                    "summary": "Heir to House Atreides on Arrakis.",
                }
            ]
        }
    )
    llm = StubLLM(DisambiguationDecision(same_entity=False))
    resolver = EntityResolver(llm=llm, settings=Settings(), graph=graph)  # type: ignore[arg-type]

    eid, canonical = resolver.resolve("Character", "Paul Atreides", summary="Duke's son.")
    assert eid == "chr_42"
    assert canonical == "Paul Atreides"
    assert llm.calls == 0


def test_resolver_disambiguates_single_word_name_to_prevent_flat_graph_collision() -> None:
    graph = StubGraph(
        {
            "Character": [
                {
                    "id": "chr_paul_dune",
                    "name": "Paul",
                    "normalized_name": "paul",
                    "aliases": [],
                    "summary": "Young noble on the desert planet Arrakis.",
                }
            ]
        }
    )
    # LLM says NOT the same entity because new mention is a startup investor
    llm = StubLLM(DisambiguationDecision(same_entity=False, reason="Different person and era"))
    resolver = EntityResolver(llm=llm, settings=Settings(), graph=graph)  # type: ignore[arg-type]

    eid, canonical = resolver.resolve(
        "Character",
        "Paul",
        summary="Silicon Valley essayist and co-founder of Y Combinator.",
    )
    assert eid is None
    assert canonical == "Paul"
    assert llm.calls == 1


def test_resolver_fuzzy_match_confirmed_by_llm() -> None:
    graph = StubGraph(
        {
            "Organization": [
                {
                    "id": "org_1",
                    "name": "East India Trading Company",
                    "normalized_name": "east india trading company",
                    "aliases": [],
                    "summary": "Colonial maritime corporation.",
                }
            ]
        }
    )
    llm = StubLLM(
        DisambiguationDecision(
            same_entity=True,
            matched_id="org_1",
            canonical_name="East India Trading Company",
            reason="Same maritime corporation.",
        )
    )
    resolver = EntityResolver(llm=llm, settings=Settings(), graph=graph)  # type: ignore[arg-type]

    eid, canonical = resolver.resolve(
        "Organization",
        "East India Company",
        summary="British colonial trade company.",
    )
    assert eid == "org_1"
    assert canonical == "East India Trading Company"
    assert llm.calls == 1
