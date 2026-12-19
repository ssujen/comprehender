"""Rolling document cast memory and cross-document entity resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from comprehender.config import Settings
from comprehender.graph import FalkorGraphStore
from comprehender.llm import StructuredLLM
from comprehender.models import DisambiguationDecision, dedupe_strings, normalize_name


@dataclass
class TrackedEntity:
    """In-memory representation of a resolved entity for fast matching."""

    entity_id: str
    label: str
    canonical_name: str
    aliases: list[str] = field(default_factory=list)
    summary: str = ""

    def all_names(self) -> list[str]:
        return dedupe_strings([self.canonical_name, *self.aliases])


class DocumentCastMemory:
    """Tracks entities seen so far within the current document for alias continuity across chunks."""

    def __init__(self) -> None:
        # (label, normalized_name_or_alias) -> TrackedEntity
        self._lookup: dict[tuple[str, str], TrackedEntity] = {}
        # (label, entity_id) -> TrackedEntity
        self._by_id: dict[tuple[str, str], TrackedEntity] = {}

    def register(
        self,
        label: str,
        entity_id: str,
        canonical_name: str,
        aliases: list[str] | None = None,
        summary: str = "",
    ) -> TrackedEntity:
        """Register or update an entity in the rolling document memory."""
        key = (label, entity_id)
        existing = self._by_id.get(key)
        all_aliases = dedupe_strings((existing.aliases if existing else []) + list(aliases or []))
        if existing:
            if summary and summary not in existing.summary:
                existing.summary = f"{existing.summary} {summary}".strip()[:400]
            existing.aliases = all_aliases
            tracked = existing
        else:
            tracked = TrackedEntity(
                entity_id=entity_id,
                label=label,
                canonical_name=canonical_name,
                aliases=all_aliases,
                summary=summary.strip()[:400],
            )
            self._by_id[key] = tracked

        for name in tracked.all_names():
            norm = normalize_name(name)
            if norm:
                self._lookup[(label, norm)] = tracked
        return tracked

    def find(self, label: str, name: str, aliases: list[str] | None = None) -> TrackedEntity | None:
        """Find a matching entity already resolved in this document."""
        candidates = [name, *(aliases or [])]
        for candidate in candidates:
            norm = normalize_name(candidate)
            if norm and (label, norm) in self._lookup:
                return self._lookup[(label, norm)]
        return None

    def find_any_actor(self, name: str) -> TrackedEntity | None:
        """Find a Character or Organization by name/alias within this document."""
        return self.find("Character", name) or self.find("Organization", name)

    def format_prompt_context(self, max_characters: int = 25, max_orgs: int = 15) -> str:
        """Render a compact cast summary to condition Stage A extraction on later chunks."""
        chars = [e for (lbl, _), e in self._by_id.items() if lbl == "Character"][:max_characters]
        orgs = [e for (lbl, _), e in self._by_id.items() if lbl == "Organization"][:max_orgs]
        if not chars and not orgs:
            return "None yet (this is the beginning of the document)."

        lines: list[str] = []
        if chars:
            lines.append("Known Characters so far:")
            for c in chars:
                alias_str = f" (aliases: {', '.join(c.aliases[:4])})" if c.aliases else ""
                note = f" — {c.summary[:120]}" if c.summary else ""
                lines.append(f"- {c.canonical_name}{alias_str}{note}")
        if orgs:
            lines.append("Known Organizations so far:")
            for o in orgs:
                alias_str = f" (aliases: {', '.join(o.aliases[:3])})" if o.aliases else ""
                lines.append(f"- {o.canonical_name}{alias_str}")
        return "\n".join(lines)


class EntityResolver:
    """Resolves entity mentions using rolling cast memory + fuzzy search + Gemma-4 disambiguation."""

    def __init__(
        self,
        llm: StructuredLLM,
        settings: Settings,
        graph: FalkorGraphStore | None = None,
        dry_run: bool = False,
        world_id: str | None = None,
    ) -> None:
        self.llm = llm
        self.settings = settings
        self.graph = graph
        self.dry_run = dry_run
        self.world_id = world_id
        self.memory = DocumentCastMemory()
        self._graph_cache: dict[str, list[dict[str, Any]]] = {}

    def _get_graph_entities(self, label: str) -> list[dict[str, Any]]:
        if self.dry_run or self.graph is None:
            return []
        if label not in self._graph_cache:
            if self.world_id is not None:
                self._graph_cache[label] = self.graph.list_entities_for_resolution(
                    label, world_id=self.world_id
                )
            else:
                self._graph_cache[label] = self.graph.list_entities_for_resolution(label)
        return self._graph_cache[label]

    def record_in_cache(
        self,
        label: str,
        entity_id: str,
        canonical_name: str,
        aliases: list[str],
        summary: str,
    ) -> None:
        """Keep local graph cache and rolling document memory synchronized after upsert."""
        self.memory.register(label, entity_id, canonical_name, aliases, summary)
        if self.dry_run or self.graph is None:
            return
        cache = self._get_graph_entities(label)
        for item in cache:
            if item["id"] == entity_id:
                item["aliases"] = dedupe_strings(list(item.get("aliases") or []) + aliases)
                if summary and summary not in item.get("summary", ""):
                    item["summary"] = f"{item.get('summary', '')} {summary}".strip()[:400]
                return
        cache.append(
            {
                "id": entity_id,
                "name": canonical_name,
                "normalized_name": normalize_name(canonical_name),
                "aliases": dedupe_strings(aliases),
                "summary": summary.strip()[:400],
            }
        )

    def _find_candidates(
        self,
        label: str,
        name: str,
        aliases: list[str],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Return (auto_exact_match, candidate_list_for_llm_disambiguation)."""
        existing = self._get_graph_entities(label)
        if not existing:
            return None, []

        mention_norms = {normalize_name(n) for n in [name, *aliases] if normalize_name(n)}
        if not mention_norms:
            return None, []

        exact_multi_word: dict[str, Any] | None = None
        scored: list[tuple[float, dict[str, Any]]] = []

        for entity in existing:
            ent_names = [entity["name"], *entity.get("aliases", [])]
            ent_norms = {normalize_name(n) for n in ent_names if normalize_name(n)}

            overlap = mention_norms & ent_norms
            if overlap:
                # Auto-merge unambiguous multi-word exact matches (e.g., "elizabeth bennet")
                # Single-word names (e.g., "paul", "john") still go through LLM disambiguation
                # to prevent false merges across unrelated documents in the flat graph.
                if any(" " in m for m in overlap):
                    exact_multi_word = entity
                    break
                scored.append((100.0, entity))
                continue

            best_score = 0.0
            for m_norm in mention_norms:
                for e_norm in ent_norms:
                    score = max(
                        fuzz.token_sort_ratio(m_norm, e_norm),
                        fuzz.WRatio(m_norm, e_norm),
                    )
                    if score > best_score:
                        best_score = float(score)

            if best_score >= self.settings.fuzzy_match_threshold:
                scored.append((best_score, entity))

        if exact_multi_word is not None:
            return exact_multi_word, []

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_candidates = [ent for _, ent in scored[: self.settings.fuzzy_candidate_limit]]
        return None, top_candidates

    def _disambiguate_with_llm(
        self,
        label: str,
        name: str,
        aliases: list[str],
        summary: str,
        candidates: list[dict[str, Any]],
    ) -> DisambiguationDecision:
        system_prompt = (
            f"You are an entity resolution specialist for a knowledge graph of {label} nodes. "
            "Decide whether the newly extracted mention refers to the EXACT SAME real or fictional "
            "entity as one of the existing graph candidates, or if it is a distinct entity that "
            "merely shares a similar or common name. Be conservative: only return same_entity=true "
            "when context, aliases, or roles clearly agree."
        )
        candidate_payload = [
            {
                "id": c["id"],
                "name": c["name"],
                "aliases": c.get("aliases", [])[:6],
                "summary": (c.get("summary") or "")[:240],
            }
            for c in candidates
        ]
        user_prompt = (
            f"Entity Type: {label}\n"
            f"New Mention: {name}\n"
            f"New Mention Aliases: {', '.join(aliases) or 'none'}\n"
            f"New Mention Context: {summary or 'no summary provided'}\n\n"
            f"Existing Candidates:\n{json.dumps(candidate_payload, ensure_ascii=False, indent=2)}"
        )
        return self.llm.complete_structured(system_prompt, user_prompt, DisambiguationDecision)

    def resolve(
        self,
        label: str,
        name: str,
        aliases: list[str] | None = None,
        summary: str = "",
    ) -> tuple[str | None, str]:
        """Resolve an entity mention to (existing_id_or_None, canonical_name)."""
        clean_name = name.strip()
        alias_list = dedupe_strings(aliases or [])

        # 1. Fast path: already seen in this document
        doc_match = self.memory.find(label, clean_name, alias_list)
        if doc_match is not None:
            return doc_match.entity_id, doc_match.canonical_name

        # 2. Cross-document flat-graph lookup
        auto_match, candidates = self._find_candidates(label, clean_name, alias_list)
        if auto_match is not None:
            return str(auto_match["id"]), str(auto_match["name"])

        if candidates:
            decision = self._disambiguate_with_llm(
                label=label,
                name=clean_name,
                aliases=alias_list,
                summary=summary,
                candidates=candidates,
            )
            valid_ids = {str(c["id"]): str(c["name"]) for c in candidates}
            if decision.same_entity and decision.matched_id in valid_ids:
                return decision.matched_id, valid_ids[decision.matched_id]

        # 3. Distinct new entity
        return None, clean_name
