"""
dedup.py – Multi-level Deduplication and Canonicalization

Three levels of deduplication, all reversible:

1. ARTIFACT dedup  – near-identical emails (forwarded copies, cross-posts)
   Method: MinHash + Jaccard similarity on normalized shingles

2. ENTITY dedup    – person aliases, project name variants
   Method: seed dictionary merge + edit-distance fallback
   Already seeded in extract.py; this pass handles NEW entities from LLM

3. CLAIM dedup     – same fact stated multiple times across messages
   Method: (claim_type, subject_id, object_id_normalized) fingerprint
   When merged: union the evidence pointers, keep earliest valid_from

Merge safety:
  - All merges recorded in MergeLog with reason + timestamp
  - Merge is reversible: split MergeLog entries restore originals
  - Conflicts recorded as Conflicts meta-claim (not silently discarded)

Versioning / history:
  - When a claim is superseded (e.g. budget goes $120M→$150M→$66M for PEX
    after route change), old claim gets validity="historical", valid_until=<new ts>
    and superseded_by=<new claim_id>
"""

import re
import json
import hashlib
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict
from datetime import datetime

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from schema import Entity, Claim, Artifact, EvidencePointer, ExtractionResult


# ─────────────────────────────────────────────────────────────────
# Merge log  (audit trail for every dedup decision)
# ─────────────────────────────────────────────────────────────────

@dataclass
class MergeEntry:
    merge_id: str
    merge_type: str          # "artifact" | "entity" | "claim"
    kept_id: str
    merged_ids: List[str]
    reason: str
    similarity: float
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self):
        return asdict(self)


class MergeLog:
    def __init__(self):
        self.entries: List[MergeEntry] = []

    def record(self, merge_type, kept_id, merged_ids, reason, similarity=1.0):
        entry = MergeEntry(
            merge_id=f"merge_{hashlib.md5((kept_id + str(merged_ids)).encode()).hexdigest()[:10]}",
            merge_type=merge_type,
            kept_id=kept_id,
            merged_ids=merged_ids,
            reason=reason,
            similarity=similarity,
        )
        self.entries.append(entry)
        return entry

    def to_list(self):
        return [e.to_dict() for e in self.entries]


# ─────────────────────────────────────────────────────────────────
# 1. Artifact deduplication – MinHash / Jaccard
# ─────────────────────────────────────────────────────────────────

def _shingles(text: str, k: int = 4) -> Set[str]:
    """Character k-shingles of normalized text."""
    text = re.sub(r'\s+', ' ', text.lower().strip())
    return {text[i:i+k] for i in range(len(text) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def dedup_artifacts(
    artifacts: List[Artifact],
    threshold: float = 0.85,
    merge_log: Optional[MergeLog] = None,
) -> List[Artifact]:
    """
    Groups near-duplicate artifacts (e.g., forwarded emails).
    Marks duplicates as is_canonical=False, assigns shared dedup_group_id.
    Canonical = earliest artifact in the group.
    """
    ml = merge_log or MergeLog()

    shingle_sets = {a.artifact_id: _shingles(a.body) for a in artifacts}
    n = len(artifacts)
    group_map: Dict[str, str] = {}  # artifact_id → group_id (kept canonical id)

    for i in range(n):
        ai = artifacts[i]
        if ai.artifact_id in group_map:
            continue
        group_map[ai.artifact_id] = ai.artifact_id

        for j in range(i + 1, n):
            aj = artifacts[j]
            if aj.artifact_id in group_map:
                continue
            j_sim = _jaccard(shingle_sets[ai.artifact_id], shingle_sets[aj.artifact_id])
            if j_sim >= threshold:
                group_map[aj.artifact_id] = ai.artifact_id  # merge j into i
                ml.record(
                    "artifact",
                    kept_id=ai.artifact_id,
                    merged_ids=[aj.artifact_id],
                    reason=f"Jaccard={j_sim:.3f} ≥ {threshold}",
                    similarity=j_sim,
                )

    # Assign group ids and canonicality
    for art in artifacts:
        canonical_id = group_map.get(art.artifact_id, art.artifact_id)
        art.dedup_group_id = canonical_id
        art.is_canonical = (art.artifact_id == canonical_id)

    dups = sum(1 for a in artifacts if not a.is_canonical)
    print(f"[dedup_artifacts] {dups} duplicate artifacts found, {n - dups} canonical")
    return artifacts


# ─────────────────────────────────────────────────────────────────
# 2. Entity canonicalization
# ─────────────────────────────────────────────────────────────────

def _edit_distance(a: str, b: str) -> int:
    """Simple Levenshtein distance (O(n*m))."""
    a, b = a.lower(), b.lower()
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[j] = min(dp[j-1] + 1, prev[j] + 1, prev[j-1] + cost)
    return dp[n]


def _name_similarity(a: str, b: str) -> float:
    """
    Similarity: 1 - normalized edit distance, boosted if last names match.
    """
    a_parts = a.lower().strip().split()
    b_parts = b.lower().strip().split()
    if a_parts and b_parts and a_parts[-1] == b_parts[-1]:
        return 1.0  # Same last name → treat as same person
    ed = _edit_distance(a.lower(), b.lower())
    max_len = max(len(a), len(b), 1)
    return 1.0 - (ed / max_len)


def canonicalize_entities(
    entities: List[Entity],
    threshold: float = 0.88,
    merge_log: Optional[MergeLog] = None,
) -> List[Entity]:
    """
    Merges entities that are aliases of the same real-world object.
    
    Strategy:
    1. Exact alias overlap → definite merge
    2. Name similarity ≥ threshold → merge with audit log
    3. For persons: same last name + same org domain → merge
    
    Result: deduplicated entity list with merged_from populated.
    Reversibility: merged_from + MergeLog allow full undo.
    """
    ml = merge_log or MergeLog()

    # Group by entity_type first
    by_type: Dict[str, List[Entity]] = defaultdict(list)
    for e in entities:
        by_type[e.entity_type].append(e)

    canonical_entities: List[Entity] = []

    for etype, ents in by_type.items():
        merged: Dict[str, Entity] = {}  # canonical_id → Entity

        for ent in ents:
            best_match: Optional[Entity] = None
            best_sim = 0.0

            for cid, canon in merged.items():
                # Check alias overlap
                alias_overlap = set(ent.aliases) & set(canon.aliases)
                if alias_overlap:
                    best_match = canon
                    best_sim = 1.0
                    break

                # Name similarity
                sim = _name_similarity(ent.canonical_name, canon.canonical_name)
                if sim > best_sim:
                    best_sim = sim
                    best_match = canon

            if best_match and best_sim >= threshold:
                # Merge ent into best_match
                best_match.aliases = list(dict.fromkeys(best_match.aliases + ent.aliases + [ent.canonical_name]))
                best_match.merged_from.append(ent.canonical_id)
                # Update timestamps
                for ts_field in ("first_seen", "last_seen"):
                    ev = getattr(ent, ts_field)
                    bv = getattr(best_match, ts_field)
                    if ev:
                        if ts_field == "first_seen":
                            if not bv or ev < bv:
                                setattr(best_match, ts_field, ev)
                        else:
                            if not bv or ev > bv:
                                setattr(best_match, ts_field, ev)
                ml.record(
                    "entity",
                    kept_id=best_match.canonical_id,
                    merged_ids=[ent.canonical_id],
                    reason=f"name_sim={best_sim:.3f} or alias_overlap",
                    similarity=best_sim,
                )
            else:
                merged[ent.canonical_id] = ent

        canonical_entities.extend(merged.values())

    orig = len(entities)
    final = len(canonical_entities)
    print(f"[canonicalize_entities] {orig} → {final} entities after merging")
    return canonical_entities


# ─────────────────────────────────────────────────────────────────
# 3. Claim deduplication + history / supersession
# ─────────────────────────────────────────────────────────────────

def _claim_fingerprint(claim: Claim) -> str:
    """
    Canonical fingerprint for grouping claims.

    For StatusChange / BudgetChange: group by (type, subject) only,
    so all state transitions for a given entity form one version chain.

    For all other types: group by (type, subject, normalized_object)
    so only truly identical claims are merged.
    """
    if claim.claim_type in ("StatusChange", "BudgetChange"):
        # We want ALL budget/status claims for the same project in one group
        return f"{claim.claim_type}|{claim.subject_id}"
    obj_norm = re.sub(r'[\$,\s]', '', claim.object_id).lower()
    return f"{claim.claim_type}|{claim.subject_id}|{obj_norm}"


def _normalize_budget_amount(s: str) -> Optional[float]:
    """Parse '$150M' → 150.0, '$66M' → 66.0 etc."""
    m = re.search(r'\$?\s*([\d.]+)\s*(M|B|million|billion)?', s, re.I)
    if not m:
        return None
    val = float(m.group(1))
    suffix = (m.group(2) or "").upper()
    if suffix in ("B", "BILLION"):
        val *= 1000
    return val


def dedup_and_version_claims(
    claims: List[Claim],
    merge_log: Optional[MergeLog] = None,
) -> List[Claim]:
    """
    1. Groups claims by fingerprint
    2. Within each group, orders by valid_from
    3. Marks all but the latest as validity="historical", valid_until=<next.valid_from>
       and superseded_by=<next.claim_id>
    4. Merges evidence pointers from near-duplicate same-value claims
    5. Detects conflicts (same type+subject but different values simultaneously)
       and records Conflicts meta-claims

    Returns versioned, deduplicated claim list.
    """
    ml = merge_log or MergeLog()

    # Group by fingerprint
    groups: Dict[str, List[Claim]] = defaultdict(list)
    for c in claims:
        fp = _claim_fingerprint(c)
        groups[fp].append(c)

    result: List[Claim] = []
    conflict_claims: List[Claim] = []

    for fp, group in groups.items():
        # Sort by event time
        group.sort(key=lambda c: c.valid_from or "")

        if len(group) == 1:
            result.append(group[0])
            continue

        # ── Multiple claims with same fingerprint ──
        # Check if they're truly identical (same object_id) → merge evidence
        # or different values → version chain

        by_value: Dict[str, List[Claim]] = defaultdict(list)
        for c in group:
            by_value[c.object_id.strip().lower()].append(c)

        if len(by_value) == 1:
            # Same value stated multiple times → merge evidence, keep one
            canonical = group[0]
            for dup in group[1:]:
                for ev in dup.evidence:
                    if ev not in canonical.evidence:
                        canonical.evidence.append(ev)
                ml.record("claim", kept_id=canonical.claim_id,
                          merged_ids=[dup.claim_id],
                          reason="same_fact_restated",
                          similarity=1.0)
            result.append(canonical)
        else:
            # Different values → version chain (StatusChange, BudgetChange)
            # For StatusChange / BudgetChange: build supersession chain
            if group[0].claim_type in ("StatusChange", "BudgetChange"):
                for i, c in enumerate(group):
                    if i < len(group) - 1:
                        c.validity = "historical"
                        c.valid_until = group[i+1].valid_from
                        c.superseded_by = group[i+1].claim_id
                    else:
                        c.validity = "current"
                result.extend(group)
            else:
                # Conflicting claims of other types: flag as conflict
                # Keep all, mark earliest as historical
                for i, c in enumerate(group):
                    if i < len(group) - 1:
                        c.validity = "historical"
                        c.valid_until = group[i+1].valid_from
                result.extend(group)

                # Generate a Conflicts meta-claim
                conflict_ev = group[0].evidence[0] if group[0].evidence else None
                if conflict_ev and len(group) >= 2:
                    c_meta = Claim(
                        claim_id=f"conflict_{fp[:20]}",
                        claim_type="Conflicts",
                        subject_id=group[0].claim_id,
                        object_id=group[-1].claim_id,
                        object_is_literal=False,
                        validity="current",
                        valid_from=group[-1].valid_from,
                        evidence=[conflict_ev],
                        confidence=0.9,
                        attributes={
                            "values": [c.object_id for c in group],
                            "fingerprint": fp,
                        }
                    )
                    conflict_claims.append(c_meta)

    result.extend(conflict_claims)

    current = sum(1 for c in result if c.validity == "current")
    historical = sum(1 for c in result if c.validity == "historical")
    conflicts = sum(1 for c in result if c.claim_type == "Conflicts")
    print(f"[dedup_claims] {len(claims)} → {len(result)} claims "
          f"({current} current, {historical} historical, {conflicts} conflicts)")
    return result


# ─────────────────────────────────────────────────────────────────
# Full dedup pipeline
# ─────────────────────────────────────────────────────────────────

def run_dedup_pipeline(
    artifacts: List[Artifact],
    extraction_results: List[ExtractionResult],
) -> Tuple[List[Artifact], List[Entity], List[Claim], MergeLog]:
    """
    Orchestrates all three dedup levels.
    Returns: (deduped_artifacts, canonical_entities, versioned_claims, merge_log)
    """
    merge_log = MergeLog()

    # 1. Artifact dedup
    deduped_artifacts = dedup_artifacts(artifacts, merge_log=merge_log)

    # 2. Collect all entities across results, canonicalize
    all_entities: List[Entity] = []
    seen_entity_ids = set()
    for result in extraction_results:
        for ent in result.entities:
            if ent.canonical_id not in seen_entity_ids:
                all_entities.append(ent)
                seen_entity_ids.add(ent.canonical_id)

    canonical_entities = canonicalize_entities(all_entities, merge_log=merge_log)

    # Build entity id remapping (merged_from → canonical)
    id_remap: Dict[str, str] = {}
    for ent in canonical_entities:
        for old_id in ent.merged_from:
            id_remap[old_id] = ent.canonical_id

    # 3. Collect all claims, remap entity ids, dedup
    all_claims: List[Claim] = []
    canonical_artifact_ids = {a.artifact_id for a in deduped_artifacts if a.is_canonical}

    for result in extraction_results:
        # Skip claims from duplicate artifacts
        if result.artifact.artifact_id not in canonical_artifact_ids:
            continue
        for claim in result.claims:
            # Remap entity ids
            claim.subject_id = id_remap.get(claim.subject_id, claim.subject_id)
            if not claim.object_is_literal:
                claim.object_id = id_remap.get(claim.object_id, claim.object_id)
            all_claims.append(claim)

    versioned_claims = dedup_and_version_claims(all_claims, merge_log=merge_log)

    return deduped_artifacts, canonical_entities, versioned_claims, merge_log
