"""Emergent taxonomy (Archetype / SocietyType) and entity consolidation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from comprehender.graph import FalkorGraphStore
from comprehender.llm import StructuredLLM
from comprehender.models import ConsolidationGroup, ConsolidationResult, normalize_name


@dataclass
class ConsolidationReport:
    """Proposed or applied consolidation merges."""

    archetype_merges: list[tuple[str, str, str]] = field(default_factory=list)
    society_type_merges: list[tuple[str, str, str]] = field(default_factory=list)
    applied: bool = False


class Consolidator:
    """Uses Gemma 4 E4B to identify and merge near-duplicate emergent taxonomy labels."""

    def __init__(self, graph: FalkorGraphStore, llm: StructuredLLM) -> None:
        self.graph = graph
        self.llm = llm

    def _propose_merges(
        self,
        label: Literal["Archetype", "SocietyType"],
        items: list[dict[str, str]],
    ) -> list[ConsolidationGroup]:
        if len(items) < 2:
            return []

        system_prompt = (
            f"You are cleaning an emergent ontology of {label} labels in a knowledge graph. "
            "Identify ONLY true synonyms, plural/singular variants, or spelling duplicates that "
            "clearly represent the exact same concept (for example, 'Rebel' and 'Rebels', or "
            "'CEO' and 'Chief Executive Officer'). Do NOT merge distinct concepts.\n"
            "For each duplicate group, pick the clearest existing label as `canonical_name` "
            "and list the others in `duplicates`. Return an empty list if no merges are needed."
        )
        user_prompt = json.dumps(items, ensure_ascii=False, indent=2)
        result = self.llm.complete_structured(system_prompt, user_prompt, ConsolidationResult)
        return result.groups

    def consolidate_taxonomy(self, *, dry_run: bool = False) -> ConsolidationReport:
        """Find and optionally merge duplicate Archetype and SocietyType nodes."""
        report = ConsolidationReport(applied=not dry_run)
        taxonomy = self.graph.list_existing_taxonomy(limit=200)

        # 1. Consolidate Archetypes
        arch_items = taxonomy.get("archetypes", [])
        arch_by_norm = {normalize_name(a["name"]): a["name"] for a in arch_items}
        for group in self._propose_merges("Archetype", arch_items):
            can = arch_by_norm.get(normalize_name(group.canonical_name))
            if not can:
                continue
            for dup in group.duplicates:
                dup_exact = arch_by_norm.get(normalize_name(dup))
                if not dup_exact or normalize_name(dup_exact) == normalize_name(can):
                    continue
                report.archetype_merges.append((dup_exact, can, group.reason))
                if not dry_run:
                    self.graph.merge_taxonomy_nodes("Archetype", dup_exact, can)

        # 2. Consolidate SocietyTypes
        soc_items = taxonomy.get("society_types", [])
        soc_by_norm = {normalize_name(s["name"]): s["name"] for s in soc_items}
        for group in self._propose_merges("SocietyType", soc_items):
            can = soc_by_norm.get(normalize_name(group.canonical_name))
            if not can:
                continue
            for dup in group.duplicates:
                dup_exact = soc_by_norm.get(normalize_name(dup))
                if not dup_exact or normalize_name(dup_exact) == normalize_name(can):
                    continue
                report.society_type_merges.append((dup_exact, can, group.reason))
                if not dry_run:
                    self.graph.merge_taxonomy_nodes("SocietyType", dup_exact, can)

        return report
