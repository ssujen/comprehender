"""Tests for World-scoped entity resolution and HybridSearchIndex (semantic + lexical fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comprehender.config import Settings
from comprehender.models import DisambiguationDecision
from comprehender.resolver import EntityResolver
from comprehender.search import EmbeddingStore, HybridSearchIndex, cosine_similarity


class FakeWorldScopedGraph:
    """In-memory graph stub supporting World-scoped entity lists and searchable docs."""

    def __init__(self) -> None:
        self.entities_by_world: dict[tuple[str, str], list[dict[str, Any]]] = {
            ("Character", "wrl_fantasy"): [
                {
                    "id": "chr_arthur_fantasy",
                    "name": "Arthur Pendragon",
                    "normalized_name": "arthur pendragon",
                    "aliases": ["King Arthur"],
                    "summary": "Sword-bearing monarch of Camelot.",
                }
            ],
            ("Character", "wrl_scifi"): [
                {
                    "id": "chr_arthur_scifi",
                    "name": "Arthur Pendragon",
                    "normalized_name": "arthur pendragon",
                    "aliases": ["Commander Arthur"],
                    "summary": "Starship captain on Mars.",
                }
            ],
        }
        self.docs: list[dict[str, Any]] = [
            {
                "id": "wrl_fantasy",
                "label": "World",
                "name": "Avalon",
                "world_id": "wrl_fantasy",
                "world_name": "Avalon",
                "summary": "Fog-bound medieval kingdom of knights and ancient oaths.",
                "tags": ["dark fantasy", "melancholic"],
                "archetypes": [],
                "society_types": [],
                "searchable_text": "Avalon dark fantasy fog knights oaths magic",
                "props": {"id": "wrl_fantasy", "name": "Avalon"},
            },
            {
                "id": "chr_cynical",
                "label": "Character",
                "name": "Vespera",
                "world_id": "wrl_fantasy",
                "world_name": "Avalon",
                "summary": "A disillusioned royal tactician who distrusts idealism.",
                "tags": ["cynical", "calculating", "Mentor"],
                "archetypes": ["Sage"],
                "society_types": ["Royal Tactician"],
                "searchable_text": "Vespera disillusioned royal tactician cynical mentor Sage",
                "props": {"id": "chr_cynical", "name": "Vespera"},
            },
            {
                "id": "evt_banquet",
                "label": "Event",
                "name": "The Red Toast",
                "world_id": "wrl_fantasy",
                "world_name": "Avalon",
                "summary": "Poisoned chalices turn the coronation feast into a palace coup.",
                "tags": ["betrayal", "political_coup"],
                "archetypes": [],
                "society_types": [],
                "searchable_text": "The Red Toast poisoned coronation feast palace coup betrayal",
                "props": {"id": "evt_banquet", "name": "The Red Toast"},
            },
        ]

    def list_entities_for_resolution(
        self, label: str, *, world_id: str | None = None
    ) -> list[dict[str, Any]]:
        if world_id:
            return list(self.entities_by_world.get((label, world_id), []))
        merged: list[dict[str, Any]] = []
        for (lbl, _), ents in self.entities_by_world.items():
            if lbl == label:
                merged.extend(ents)
        return merged

    def list_searchable_documents(self, *, world_id: str | None = None) -> list[dict[str, Any]]:
        if world_id:
            return [d for d in self.docs if d["world_id"] == world_id]
        return list(self.docs)


class FakeDisambigLLM:
    def complete_structured(self, system_prompt: str, user_prompt: str, response_model: type[Any]) -> Any:
        return DisambiguationDecision(same_entity=False)

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"


class FakeEmbeddingLLM:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> list[list[float]] | None:
        if not self.available:
            return None
        # Deterministic 3D concept vectors: [magic/world, mentor/cynic, betrayal/coup]
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v = [
                1.0 if any(w in low for w in ("avalon", "magic", "knight", "kingdom")) else 0.05,
                1.0 if any(w in low for w in ("mentor", "cynic", "tactician", "sage", "vespera")) else 0.05,
                1.0 if any(w in low for w in ("coup", "poison", "betrayal", "toast", "feast")) else 0.05,
            ]
            vecs.append(v)
        return vecs


def test_world_scoped_resolver_prevents_cross_world_collision() -> None:
    graph = FakeWorldScopedGraph()
    settings = Settings()

    # Same name in Fantasy World resolves to Fantasy Arthur
    res_fantasy = EntityResolver(
        FakeDisambigLLM(), settings, graph=graph, world_id="wrl_fantasy"  # type: ignore[arg-type]
    )
    eid, canon = res_fantasy.resolve("Character", "Arthur Pendragon")
    assert eid == "chr_arthur_fantasy"
    assert canon == "Arthur Pendragon"

    # Same name in a brand-new third World does NOT collide with Fantasy or Sci-Fi Arthur
    res_new = EntityResolver(
        FakeDisambigLLM(), settings, graph=graph, world_id="wrl_noir"  # type: ignore[arg-type]
    )
    eid_new, canon_new = res_new.resolve("Character", "Arthur Pendragon")
    assert eid_new is None
    assert canon_new == "Arthur Pendragon"


def test_hybrid_search_semantic_and_lexical_fallback(tmp_path: Path) -> None:
    graph = FakeWorldScopedGraph()
    db_path = tmp_path / "embeddings.db"
    idx = HybridSearchIndex(db_path, embedding_model="nomic-embed-text")

    # 1. Index with fake embeddings
    emb_llm = FakeEmbeddingLLM(available=True)
    stats = idx.index_graph(graph, emb_llm)  # type: ignore[arg-type]
    assert stats["total_docs"] == 3
    assert stats["indexed_vectors"] == 3
    assert EmbeddingStore(db_path).count("nomic-embed-text") == 3

    # Re-indexing unchanged docs hits cache
    stats2 = idx.index_graph(graph, emb_llm)  # type: ignore[arg-type]
    assert stats2["indexed_vectors"] == 0
    assert stats2["skipped_cached"] == 3

    # 2. Semantic query finds the betrayal event first
    hits = idx.search(graph, "poison palace coup", llm=emb_llm)  # type: ignore[arg-type]
    assert hits
    assert hits[0].id == "evt_banquet"
    assert hits[0].match_mode in {"hybrid", "semantic"}

    # 3. Archetype filter scopes to Sage characters
    sage_hits = idx.search(graph, "", archetype="Sage")  # type: ignore[arg-type]
    assert [h.id for h in sage_hits] == ["chr_cynical"]

    # 4. Graceful lexical fallback when embedding backend is unavailable
    offline_llm = FakeEmbeddingLLM(available=False)
    fallback_hits = idx.search(graph, "Vespera", llm=offline_llm)  # type: ignore[arg-type]
    assert fallback_hits
    assert fallback_hits[0].id == "chr_cynical"
    assert fallback_hits[0].match_mode == "lexical"
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) > 0.99
