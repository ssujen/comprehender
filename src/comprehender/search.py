"""Hybrid graph + semantic vector search index backed by SQLite and Ollama embeddings."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from comprehender.graph import FalkorGraphStore
from comprehender.models import normalize_name

SEARCHABLE_LABELS = ("World", "Character", "Event", "Location", "Organization", "WorldElement")

LABEL_ALIASES: dict[str, str] = {
    "world": "World",
    "worlds": "World",
    "character": "Character",
    "characters": "Character",
    "char": "Character",
    "event": "Event",
    "events": "Event",
    "location": "Location",
    "locations": "Location",
    "loc": "Location",
    "organization": "Organization",
    "organizations": "Organization",
    "org": "Organization",
    "orgs": "Organization",
    "world_element": "WorldElement",
    "world-element": "WorldElement",
    "world-elements": "WorldElement",
    "worldelement": "WorldElement",
}


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Pure-Python cosine similarity between two equal-length float vectors."""
    if not a or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 1e-12:
        return 0.0
    return dot / denom


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


@dataclass
class SearchHit:
    """A ranked search result card returned to CLI or Web Studio."""

    id: str
    label: str
    name: str
    world_id: str
    world_name: str
    summary: str
    tags: list[str]
    archetypes: list[str]
    society_types: list[str]
    score: float
    match_mode: str  # "browse" | "hybrid" | "semantic" | "lexical"
    props: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "name": self.name,
            "world_id": self.world_id,
            "world_name": self.world_name,
            "summary": self.summary,
            "tags": self.tags,
            "archetypes": self.archetypes,
            "society_types": self.society_types,
            "score": round(self.score, 4),
            "match_mode": self.match_mode,
        }


class EmbeddingStore:
    """SQLite store for cached entity embeddings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_embeddings (
                    entity_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    label TEXT NOT NULL,
                    world_id TEXT NOT NULL DEFAULT '',
                    text_hash TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (entity_id, model)
                )
                """
            )

    def get_hashes(self, model: str) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT entity_id, text_hash FROM entity_embeddings WHERE model = ?",
                (model,),
            ).fetchall()
        return {str(r["entity_id"]): str(r["text_hash"]) for r in rows}

    def upsert_many(
        self,
        model: str,
        records: list[tuple[str, str, str, str, list[float]]],
    ) -> int:
        """Upsert (entity_id, label, world_id, text_hash, vector) rows."""
        if not records:
            return 0
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO entity_embeddings
                    (entity_id, model, label, world_id, text_hash, vector, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id, model) DO UPDATE SET
                    label = excluded.label,
                    world_id = excluded.world_id,
                    text_hash = excluded.text_hash,
                    vector = excluded.vector,
                    updated_at = excluded.updated_at
                """,
                [
                    (eid, model, label, wid, thash, _pack_vector(vec), now)
                    for eid, label, wid, thash, vec in records
                ],
            )
        return len(records)

    def load_vectors(self, model: str) -> dict[str, list[float]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT entity_id, vector FROM entity_embeddings WHERE model = ?",
                (model,),
            ).fetchall()
        return {str(r["entity_id"]): _unpack_vector(bytes(r["vector"])) for r in rows}

    def count(self, model: str | None = None) -> int:
        with self._connect() as conn:
            if model:
                row = conn.execute(
                    "SELECT COUNT(*) FROM entity_embeddings WHERE model = ?",
                    (model,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM entity_embeddings").fetchone()
        return int(row[0]) if row else 0


class HybridSearchIndex:
    """Combines FalkorDB graph filtering, Ollama vector similarity, and rapidfuzz lexical ranking."""

    def __init__(self, embedding_db: Path, embedding_model: str = "nomic-embed-text") -> None:
        self.store = EmbeddingStore(embedding_db)
        self.embedding_model = (embedding_model or "").strip()

    def index_graph(
        self,
        graph: FalkorGraphStore,
        llm: Any | None = None,
        *,
        world_id: str | None = None,
        batch_size: int = 32,
    ) -> dict[str, int]:
        """Compute and cache embeddings for new or modified graph nodes.

        Gracefully returns indexed_vectors=0 if no embedding model is available.
        """
        docs = graph.list_searchable_documents(world_id=world_id)
        if not docs or not self.embedding_model or llm is None or not hasattr(llm, "embed_texts"):
            return {"total_docs": len(docs), "indexed_vectors": 0, "skipped_cached": 0}

        existing_hashes = self.store.get_hashes(self.embedding_model)
        to_embed: list[tuple[dict[str, Any], str]] = []
        skipped = 0
        for doc in docs:
            text = doc["searchable_text"] or doc["name"]
            thash = _hash_text(text)
            if existing_hashes.get(doc["id"]) == thash:
                skipped += 1
                continue
            to_embed.append((doc, thash))

        indexed = 0
        for start in range(0, len(to_embed), batch_size):
            batch = to_embed[start : start + batch_size]
            texts = [item[0]["searchable_text"] or item[0]["name"] for item in batch]
            vectors = llm.embed_texts(texts, model=self.embedding_model)
            if vectors is None:
                break
            rows = [
                (
                    doc["id"],
                    doc["label"],
                    doc.get("world_id", ""),
                    thash,
                    vec,
                )
                for (doc, thash), vec in zip(batch, vectors, strict=False)
            ]
            indexed += self.store.upsert_many(self.embedding_model, rows)

        return {
            "total_docs": len(docs),
            "indexed_vectors": indexed,
            "skipped_cached": skipped,
        }

    @staticmethod
    def _normalize_labels(labels: list[str] | None) -> set[str] | None:
        if not labels:
            return None
        resolved: set[str] = set()
        for raw in labels:
            key = raw.strip().lower()
            if key in LABEL_ALIASES:
                resolved.add(LABEL_ALIASES[key])
            elif raw.strip() in SEARCHABLE_LABELS:
                resolved.add(raw.strip())
        return resolved or None

    @staticmethod
    def _lexical_score(query: str, doc: dict[str, Any]) -> float:
        q_norm = normalize_name(query)
        if not q_norm:
            return 0.0
        name_norm = normalize_name(doc["name"])
        text_norm = normalize_name(doc["searchable_text"])

        if q_norm == name_norm:
            return 1.0
        if q_norm in name_norm:
            return 0.92
        if q_norm in text_norm:
            return 0.78

        name_fuzz = fuzz.WRatio(q_norm, name_norm) / 100.0
        text_fuzz = fuzz.partial_ratio(q_norm, text_norm[:1200]) / 100.0
        token_fuzz = fuzz.token_set_ratio(q_norm, text_norm[:1200]) / 100.0
        return max(name_fuzz * 0.9, text_fuzz * 0.7, token_fuzz * 0.82)

    def search(
        self,
        graph: FalkorGraphStore,
        query: str = "",
        *,
        llm: Any | None = None,
        labels: list[str] | None = None,
        world_id: str | None = None,
        archetype: str | None = None,
        society_type: str | None = None,
        limit: int = 25,
    ) -> list[SearchHit]:
        """Search and filter Worlds, Characters, Events, Locations, Organizations, and WorldElements."""
        allowed_labels = self._normalize_labels(labels)
        arch_norm = normalize_name(archetype) if archetype else ""
        soc_norm = normalize_name(society_type) if society_type else ""

        docs = graph.list_searchable_documents(world_id=world_id)
        filtered: list[dict[str, Any]] = []
        for doc in docs:
            if allowed_labels and doc["label"] not in allowed_labels:
                continue
            if arch_norm:
                doc_archs = {normalize_name(a) for a in doc.get("archetypes", [])}
                if arch_norm not in doc_archs:
                    continue
            if soc_norm:
                doc_socs = {normalize_name(s) for s in doc.get("society_types", [])}
                if soc_norm not in doc_socs:
                    continue
            filtered.append(doc)

        clean_query = query.strip()
        if not clean_query:
            filtered.sort(key=lambda d: (d["label"], d["name"].lower()))
            return [
                SearchHit(
                    id=d["id"],
                    label=d["label"],
                    name=d["name"],
                    world_id=d["world_id"],
                    world_name=d["world_name"],
                    summary=d["summary"],
                    tags=d["tags"],
                    archetypes=d["archetypes"],
                    society_types=d["society_types"],
                    score=1.0,
                    match_mode="browse",
                    props=d["props"],
                )
                for d in filtered[:limit]
            ]

        # Optional semantic vector ranking when query embedding + cached vectors exist
        query_vec: list[float] | None = None
        cached_vecs: dict[str, list[float]] = {}
        if self.embedding_model and llm is not None and hasattr(llm, "embed_texts"):
            cached_vecs = self.store.load_vectors(self.embedding_model)
            if cached_vecs:
                q_vecs = llm.embed_texts([clean_query], model=self.embedding_model)
                if q_vecs and len(q_vecs) == 1:
                    query_vec = q_vecs[0]

        hits: list[SearchHit] = []
        for doc in filtered:
            lex = self._lexical_score(clean_query, doc)
            sem = 0.0
            has_sem = False
            if query_vec is not None and doc["id"] in cached_vecs:
                sem = max(0.0, cosine_similarity(query_vec, cached_vecs[doc["id"]]))
                has_sem = True

            if has_sem:
                score = 0.62 * sem + 0.38 * lex
                mode = "hybrid" if lex >= 0.35 else "semantic"
            else:
                score = lex
                mode = "lexical"

            if score >= 0.28 or (has_sem and sem >= 0.35):
                hits.append(
                    SearchHit(
                        id=doc["id"],
                        label=doc["label"],
                        name=doc["name"],
                        world_id=doc["world_id"],
                        world_name=doc["world_name"],
                        summary=doc["summary"],
                        tags=doc["tags"],
                        archetypes=doc["archetypes"],
                        society_types=doc["society_types"],
                        score=score,
                        match_mode=mode,
                        props=doc["props"],
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]
