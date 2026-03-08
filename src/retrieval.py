"""
retrieval.py – Grounded Retrieval Engine

Given a natural language question, returns a "context pack":
  - Ranked evidence snippets (excerpt + source metadata)
  - Linked entities with current claims
  - Conflict flags where sources disagree

Retrieval strategy (hybrid):
  1. Entity linking   – find entity ids mentioned in question
  2. Claim type hint  – detect if question is about status, budget, ownership, etc.
  3. Graph traversal  – expand from matched entities to their claims + evidence
  4. TF-IDF fallback  – full-text artifact search for unmatched queries
  5. Recency + confidence ranking

Every returned item includes:
  - source_id, subject, sender, timestamp (full provenance)
  - exact excerpt with char offsets
  - validity status (current / historical)
  - conflict_flag if multiple sources disagree

Ambiguity handling:
  - Multiple matching entities: return all, ranked by centrality
  - Conflicting values: show both, label with validity + timestamps
"""

import json
import re
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent))
from schema import Entity, Claim, Artifact

# Optional: TF-IDF ranking
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ─────────────────────────────────────────────────────────────────
# Context Pack data structure
# ─────────────────────────────────────────────────────────────────

@dataclass
class EvidenceItem:
    source_id: str
    subject: str
    sender: str
    timestamp: str
    excerpt: str
    char_start: int
    char_end: int
    claim_type: str
    claim_id: str
    validity: str
    confidence: float
    relevance_score: float = 1.0
    conflict_flag: bool = False
    conflict_note: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class ContextPack:
    question: str
    retrieved_at: str
    matched_entities: List[Dict]
    evidence_items: List[EvidenceItem]
    current_facts: List[Dict]       # The "answer" facts (current validity)
    historical_facts: List[Dict]    # What used to be true
    conflicts: List[Dict]           # Contradictions across sources
    grounding_summary: str          # Human-readable provenance summary

    def to_dict(self):
        return {
            "question": self.question,
            "retrieved_at": self.retrieved_at,
            "matched_entities": self.matched_entities,
            "evidence_items": [e.to_dict() for e in self.evidence_items],
            "current_facts": self.current_facts,
            "historical_facts": self.historical_facts,
            "conflicts": self.conflicts,
            "grounding_summary": self.grounding_summary,
        }


# ─────────────────────────────────────────────────────────────────
# Retrieval engine
# ─────────────────────────────────────────────────────────────────

CLAIM_TYPE_HINTS = {
    r'\b(status|state|current|progress|phase)\b': "StatusChange",
    r'\b(budget|cost|spend|money|authorized|million|approved)\b': "BudgetChange",
    r'\b(owner|lead|responsible|who owns|who leads|managing)\b': "Owns",
    r'\b(assigned|working on|works on)\b': "WorksOn",
    r'\b(reports? to|reporting)\b': "ReportsTo",
    r'\b(decided|decision|approved|cancelled?|authorized)\b': "DecidedTo",
    r'\b(promoted|role|title|position)\b': "DecidedTo",
}


class MemoryRetriever:
    def __init__(self, graph_path: str, db_path: Optional[str] = None):
        self.graph_data = self._load_graph(graph_path)
        self.entities: Dict[str, Dict] = self.graph_data.get("entities", {})
        self.claims: Dict[str, Dict] = self.graph_data.get("claims", {})
        self.artifacts: Dict[str, Dict] = self.graph_data.get("artifacts", {})

        # Build indexes
        self._entity_name_index: Dict[str, str] = {}  # lowercased name/alias → entity_id
        self._build_entity_index()

        # TF-IDF index over artifact bodies
        self._tfidf = None
        self._tfidf_ids: List[str] = []
        if HAS_SKLEARN:
            self._build_tfidf()

        # Load evidence from SQLite if available
        self._db = None
        if db_path and Path(db_path).exists():
            import sqlite3
            self._db = sqlite3.connect(db_path)
            self._db.row_factory = sqlite3.Row

    def _load_graph(self, path: str) -> Dict:
        with open(path) as f:
            return json.load(f)

    def _build_entity_index(self):
        for eid, ent in self.entities.items():
            self._entity_name_index[ent.get("canonical_name", "").lower()] = eid
            for alias in ent.get("aliases", []):
                self._entity_name_index[alias.lower()] = eid

    def _build_tfidf(self):
        if not self.artifacts:
            return
        ids = [aid for aid, a in self.artifacts.items() if a.get("body")]
        texts = [self.artifacts[aid].get("body", "") + " " + self.artifacts[aid].get("subject", "")
                 for aid in ids]
        if not texts:
            return
        self._tfidf_ids = ids
        try:
            vec = TfidfVectorizer(max_features=5000, stop_words="english")
            self._tfidf_matrix = vec.fit_transform(texts)
            self._tfidf_vec = vec
            self._tfidf = True
        except Exception:
            self._tfidf = None

    def _link_entities(self, question: str) -> List[str]:
        """Find entity ids mentioned in question text."""
        q_lower = question.lower()
        matched = set()

        # Exact / substring match against names and aliases
        for name_lower, eid in self._entity_name_index.items():
            if name_lower in q_lower and len(name_lower) > 2:
                matched.add(eid)

        # Token overlap: question words vs entity names
        q_tokens = set(re.findall(r'\b\w{3,}\b', q_lower))
        for eid, ent in self.entities.items():
            name_tokens = set(re.findall(r'\b\w{3,}\b', ent.get("canonical_name", "").lower()))
            if name_tokens & q_tokens:
                matched.add(eid)

        return list(matched)

    def _detect_claim_type(self, question: str) -> Optional[str]:
        for pattern, ctype in CLAIM_TYPE_HINTS.items():
            if re.search(pattern, question, re.I):
                return ctype
        return None

    def _get_entity_claims(
        self, entity_id: str, claim_type_filter: Optional[str] = None
    ) -> List[Dict]:
        """Return all claims where entity is subject."""
        result = []
        for cid, claim in self.claims.items():
            if claim.get("subject_id") != entity_id:
                continue
            if claim_type_filter and claim.get("claim_type") != claim_type_filter:
                continue
            result.append(claim)
        result.sort(key=lambda c: c.get("valid_from") or "", reverse=True)
        return result

    def _get_evidence_for_claim(self, claim_id: str) -> List[Dict]:
        """Retrieve evidence from graph edges or SQLite."""
        if self._db:
            rows = self._db.execute("""
                SELECT ep.*, a.subject, a.sender, a.timestamp, a.body
                FROM evidence_pointers ep
                JOIN artifacts a ON ep.source_id = a.artifact_id
                WHERE ep.claim_id = ?
                ORDER BY ep.event_time
            """, (claim_id,)).fetchall()
            return [dict(r) for r in rows]

        # Fallback: reconstruct from graph edges in JSON
        evidence = []
        nodes = {n["id"]: n for n in self.graph_data.get("nodes", [])}
        for edge in self.graph_data.get("edges", []):
            if (edge.get("source") == f"claim/{claim_id}"
                    and edge.get("relation") == "SUPPORTED_BY"):
                artifact_node_id = edge["target"]
                art_id = artifact_node_id.replace("artifact/", "")
                art = self.artifacts.get(art_id, {})
                evidence.append({
                    "source_id": art_id,
                    "subject": art.get("subject", ""),
                    "sender": art.get("sender", ""),
                    "timestamp": art.get("timestamp", ""),
                    "excerpt": edge.get("excerpt", ""),
                    "char_start": 0,
                    "char_end": len(edge.get("excerpt", "")),
                })
        return evidence

    def _tfidf_search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Return (artifact_id, score) pairs for query."""
        if not self._tfidf:
            return []
        try:
            q_vec = self._tfidf_vec.transform([query])
            import numpy as np
            sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
            top_indices = sims.argsort()[-top_k:][::-1]
            return [(self._tfidf_ids[i], float(sims[i])) for i in top_indices if sims[i] > 0.01]
        except Exception:
            return []

    def _check_conflicts(self, claims: List[Dict]) -> List[Dict]:
        """
        Find conflicting values for same claim_type+subject_id.
        Returns list of conflict descriptions.
        """
        conflicts = []
        by_type_subj: Dict[Tuple, List[Dict]] = defaultdict(list)
        for c in claims:
            key = (c.get("claim_type"), c.get("subject_id"))
            by_type_subj[key].append(c)

        for key, group in by_type_subj.items():
            current = [c for c in group if c.get("validity") == "current"]
            if len(current) > 1:
                values = list({c.get("object_id") for c in current})
                if len(values) > 1:
                    conflicts.append({
                        "claim_type": key[0],
                        "subject_id": key[1],
                        "conflicting_values": values,
                        "claims": [c.get("claim_id") for c in current],
                    })
        return conflicts

    def retrieve(
        self, question: str, max_evidence: int = 10
    ) -> ContextPack:
        """
        Main retrieval entrypoint.

        Returns a ContextPack with grounded evidence for the question.
        Every returned item is traceable to a source artifact.
        """
        retrieved_at = datetime.utcnow().isoformat()

        # 1. Entity linking
        matched_entity_ids = self._link_entities(question)

        # 2. Claim type hint
        claim_type = self._detect_claim_type(question)

        all_relevant_claims: List[Dict] = []
        matched_entity_dicts = []

        for eid in matched_entity_ids:
            ent = self.entities.get(eid)
            if ent:
                matched_entity_dicts.append(ent)
            ent_claims = self._get_entity_claims(eid, claim_type_filter=claim_type)
            all_relevant_claims.extend(ent_claims)
            # Also get all claims if type filter yields nothing
            if not ent_claims:
                all_relevant_claims.extend(self._get_entity_claims(eid))

        # 3. TF-IDF fallback if no entity match
        if not all_relevant_claims:
            tfidf_hits = self._tfidf_search(question, top_k=5)
            for art_id, score in tfidf_hits:
                art = self.artifacts.get(art_id)
                if art:
                    # Find claims supported by this artifact
                    for edge in self.graph_data.get("edges", []):
                        if (edge.get("target") == f"artifact/{art_id}"
                                and edge.get("relation") == "SUPPORTED_BY"):
                            cid = edge["source"].replace("claim/", "")
                            c = self.claims.get(cid)
                            if c:
                                all_relevant_claims.append(c)

        # 4. Deduplicate and sort claims
        seen_claim_ids = set()
        unique_claims = []
        for c in all_relevant_claims:
            cid = c.get("claim_id")
            if cid not in seen_claim_ids:
                seen_claim_ids.add(cid)
                unique_claims.append(c)

        # 5. Build evidence items
        evidence_items: List[EvidenceItem] = []
        for claim in unique_claims[:max_evidence * 2]:
            ev_rows = self._get_evidence_for_claim(claim.get("claim_id", ""))
            conf = claim.get("confidence", 1.0)

            # Recency boost: claims from last 30 days of the dataset get +0.1
            ts = claim.get("valid_from") or ""
            recency_boost = 0.1 if ts > "2001-09-20" else 0.0
            relevance = conf + recency_boost

            for ev in ev_rows[:2]:
                ei = EvidenceItem(
                    source_id=ev.get("source_id", ""),
                    subject=ev.get("subject", ""),
                    sender=ev.get("sender", ""),
                    timestamp=ev.get("timestamp", ev.get("event_time", "")),
                    excerpt=ev.get("excerpt", ""),
                    char_start=ev.get("char_start", 0),
                    char_end=ev.get("char_end", 0),
                    claim_type=claim.get("claim_type", ""),
                    claim_id=claim.get("claim_id", ""),
                    validity=claim.get("validity", "current"),
                    confidence=conf,
                    relevance_score=relevance,
                )
                evidence_items.append(ei)

        # Sort by relevance then recency
        evidence_items.sort(key=lambda e: (e.relevance_score, e.timestamp), reverse=True)
        evidence_items = evidence_items[:max_evidence]

        # 6. Split current / historical
        current_facts = [
            {
                "claim_type": c.get("claim_type"),
                "subject_id": c.get("subject_id"),
                "object_id": c.get("object_id"),
                "valid_from": c.get("valid_from"),
                "confidence": c.get("confidence"),
                "claim_id": c.get("claim_id"),
            }
            for c in unique_claims if c.get("validity") == "current"
        ]

        historical_facts = [
            {
                "claim_type": c.get("claim_type"),
                "subject_id": c.get("subject_id"),
                "object_id": c.get("object_id"),
                "valid_from": c.get("valid_from"),
                "valid_until": c.get("valid_until"),
                "superseded_by": c.get("superseded_by"),
            }
            for c in unique_claims if c.get("validity") == "historical"
        ]

        # 7. Conflict detection
        conflicts = self._check_conflicts(unique_claims)

        # 8. Grounding summary
        sources = list({e.source_id for e in evidence_items})
        grounding_summary = (
            f"Retrieved {len(evidence_items)} evidence items from "
            f"{len(sources)} source artifact(s). "
            f"{len(current_facts)} current facts, "
            f"{len(historical_facts)} historical facts. "
            f"{len(conflicts)} conflict(s) detected."
        )

        return ContextPack(
            question=question,
            retrieved_at=retrieved_at,
            matched_entities=matched_entity_dicts,
            evidence_items=evidence_items,
            current_facts=current_facts,
            historical_facts=historical_facts,
            conflicts=conflicts,
            grounding_summary=grounding_summary,
        )


def run_example_retrievals(
    graph_path: str,
    db_path: str,
    output_path: str,
) -> Dict:
    """
    Run a set of example questions and save context packs to JSON.
    """
    retriever = MemoryRetriever(graph_path, db_path)

    questions = [
        "What is the current status of the California Power Deal?",
        "What is the current budget for Wind Farm Alpha?",
        "Who owns the Pipeline Expansion project?",
        "What was the CPD budget at its peak before cancellation?",
        "Who does Greg Whalley report to?",
        "What decisions did Jeff Skilling make about project budgets?",
        "What happened to the PEX project during the regulatory hold?",
        "Who are all the people working on Wind Farm Alpha?",
    ]

    results = {}
    for q in questions:
        pack = retriever.retrieve(q)
        results[q] = pack.to_dict()
        n_ev = len(pack.evidence_items)
        n_current = len(pack.current_facts)
        print(f"Q: {q[:60]:<60} → {n_ev} evidence, {n_current} current facts")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[retrieval] Context packs saved to {output_path}")
    return results
