"""
graph_builder.py – Memory Graph Construction

Builds a multi-layered graph:
  Nodes: Entity, Claim, Artifact
  Edges:
    Entity ──[HAS_CLAIM]──► Claim
    Claim  ──[SUPPORTED_BY]──► Artifact
    Entity ──[RELATED_TO]──► Entity  (via shared claims)

Storage:
  - NetworkX DiGraph for traversal (in-memory, serialized to JSON)
  - SQLite for the evidence/artifact store (fast lookups by source_id)
  - JSON export for visualization layer

Time semantics:
  - event_time = when the email was sent (source of truth for ordering)
  - validity window = [valid_from, valid_until] on each claim
  - "current" claims have valid_until=None
  - Historical claims are retained; graph queries filter by time if needed

Permissions (conceptual):
  - Each Artifact carries a folder/owner field
  - In production, wrap graph queries with access_filter(user_acl, node)
  - ACL resolution: entity is accessible if at least one supporting
    artifact is accessible to the requesting user
"""

import json
import sqlite3
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import asdict
from datetime import datetime

import networkx as nx

import sys
sys.path.insert(0, str(Path(__file__).parent))
from schema import Entity, Claim, Artifact, EvidencePointer
from dedup import MergeLog


# ─────────────────────────────────────────────────────────────────
# SQLite evidence store
# ─────────────────────────────────────────────────────────────────

EVIDENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id     TEXT PRIMARY KEY,
    subject         TEXT,
    sender          TEXT,
    recipients      TEXT,
    body            TEXT,
    timestamp       TEXT,
    thread_id       TEXT,
    folder          TEXT,
    dedup_group_id  TEXT,
    is_canonical    INTEGER,
    ingested_at     TEXT
);

CREATE TABLE IF NOT EXISTS evidence_pointers (
    ev_id           TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL,
    excerpt         TEXT NOT NULL,
    char_start      INTEGER,
    char_end        INTEGER,
    event_time      TEXT,
    claim_id        TEXT,
    FOREIGN KEY (source_id) REFERENCES artifacts(artifact_id)
);

CREATE INDEX IF NOT EXISTS idx_ev_source ON evidence_pointers(source_id);
CREATE INDEX IF NOT EXISTS idx_ev_claim ON evidence_pointers(claim_id);
CREATE INDEX IF NOT EXISTS idx_art_thread ON artifacts(thread_id);
CREATE INDEX IF NOT EXISTS idx_art_ts ON artifacts(timestamp);
"""


class EvidenceStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(EVIDENCE_SCHEMA)
        self.conn.commit()

    def upsert_artifact(self, art: Artifact):
        self.conn.execute("""
            INSERT OR REPLACE INTO artifacts
            (artifact_id, subject, sender, recipients, body, timestamp,
             thread_id, folder, dedup_group_id, is_canonical, ingested_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            art.artifact_id, art.subject, art.sender,
            json.dumps(art.recipients), art.body, art.timestamp,
            art.thread_id, art.folder, art.dedup_group_id,
            1 if art.is_canonical else 0, art.ingested_at,
        ))

    def upsert_evidence(self, ev: EvidencePointer, claim_id: str):
        ev_id = hashlib.md5(f"{ev.source_id}|{ev.char_start}|{claim_id}".encode()).hexdigest()
        self.conn.execute("""
            INSERT OR REPLACE INTO evidence_pointers
            (ev_id, source_id, excerpt, char_start, char_end, event_time, claim_id)
            VALUES (?,?,?,?,?,?,?)
        """, (ev_id, ev.source_id, ev.excerpt, ev.char_start, ev.char_end,
               ev.event_time, claim_id))

    def commit(self):
        self.conn.commit()

    def get_artifact(self, artifact_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_evidence_for_claim(self, claim_id: str) -> List[Dict]:
        rows = self.conn.execute("""
            SELECT ep.*, a.subject, a.sender, a.timestamp, a.body
            FROM evidence_pointers ep
            JOIN artifacts a ON ep.source_id = a.artifact_id
            WHERE ep.claim_id = ?
            ORDER BY ep.event_time
        """, (claim_id,)).fetchall()
        return [dict(r) for r in rows]

    def search_artifacts(self, query: str) -> List[Dict]:
        """Simple FTS via LIKE; replace with FTS5 in production."""
        rows = self.conn.execute("""
            SELECT * FROM artifacts
            WHERE is_canonical=1
            AND (subject LIKE ? OR body LIKE ?)
            ORDER BY timestamp
            LIMIT 20
        """, (f"%{query}%", f"%{query}%")).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.conn.close()


# ─────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────

class MemoryGraph:
    """
    Core memory graph.

    Nodes:
      entity/<id>   – Entity node
      claim/<id>    – Claim node
      artifact/<id> – Artifact node (canonical only)

    Edges:
      entity/<id> → claim/<id>     rel=SUBJECT_OF   (entity is subject of claim)
      entity/<id> ← claim/<id>     rel=OBJECT_OF    (entity is object of claim; if not literal)
      claim/<id>  → artifact/<id>  rel=SUPPORTED_BY (grounding)
      entity/<id> → entity/<id>    rel=CO_OCCURS_IN (same thread; weak signal)
    """

    def __init__(self, db_path: str = "outputs/evidence.db"):
        self.G = nx.DiGraph()
        self.store = EvidenceStore(db_path)
        self.entities: Dict[str, Entity] = {}
        self.claims: Dict[str, Claim] = {}
        self.artifacts: Dict[str, Artifact] = {}

    def add_entities(self, entities: List[Entity]):
        for ent in entities:
            self.entities[ent.canonical_id] = ent
            self.G.add_node(
                f"entity/{ent.canonical_id}",
                node_type="Entity",
                entity_type=ent.entity_type,
                label=ent.canonical_name,
                aliases=ent.aliases,
                confidence=ent.confidence,
                first_seen=ent.first_seen,
                last_seen=ent.last_seen,
                merged_from=ent.merged_from,
            )

    def add_artifacts(self, artifacts: List[Artifact]):
        for art in artifacts:
            if not art.is_canonical:
                continue
            self.artifacts[art.artifact_id] = art
            self.store.upsert_artifact(art)
            self.G.add_node(
                f"artifact/{art.artifact_id}",
                node_type="Artifact",
                label=art.subject[:60],
                sender=art.sender,
                timestamp=art.timestamp,
                thread_id=art.thread_id,
                dedup_group_id=art.dedup_group_id,
            )
        self.store.commit()

    def add_claims(self, claims: List[Claim]):
        for claim in claims:
            self.claims[claim.claim_id] = claim
            self.G.add_node(
                f"claim/{claim.claim_id}",
                node_type="Claim",
                claim_type=claim.claim_type,
                label=f"{claim.claim_type}: {claim.object_id[:50]}",
                subject_id=claim.subject_id,
                object_id=claim.object_id,
                object_is_literal=claim.object_is_literal,
                validity=claim.validity,
                valid_from=claim.valid_from,
                valid_until=claim.valid_until,
                confidence=claim.confidence,
                superseded_by=claim.superseded_by,
            )

            # Edge: entity → claim (subject)
            subj_node = f"entity/{claim.subject_id}"
            if subj_node in self.G:
                self.G.add_edge(
                    subj_node, f"claim/{claim.claim_id}",
                    relation="SUBJECT_OF",
                    weight=claim.confidence,
                )

            # Edge: claim → entity (object, if not literal)
            if not claim.object_is_literal:
                obj_node = f"entity/{claim.object_id}"
                if obj_node in self.G:
                    self.G.add_edge(
                        f"claim/{claim.claim_id}", obj_node,
                        relation="OBJECT_OF",
                        weight=claim.confidence,
                    )

            # Edge: claim → artifact (evidence grounding)
            for ev in claim.evidence:
                art_node = f"artifact/{ev.source_id}"
                if art_node in self.G:
                    self.G.add_edge(
                        f"claim/{claim.claim_id}", art_node,
                        relation="SUPPORTED_BY",
                        weight=1.0,
                        excerpt=ev.excerpt[:150],
                    )
                # Store in evidence DB
                self.store.upsert_evidence(ev, claim.claim_id)

            # Supersession edge
            if claim.superseded_by:
                self.G.add_edge(
                    f"claim/{claim.claim_id}",
                    f"claim/{claim.superseded_by}",
                    relation="SUPERSEDED_BY",
                    weight=1.0,
                )

        self.store.commit()
        print(f"[graph] Added {len(self.entities)} entities, "
              f"{len(self.artifacts)} artifacts, {len(self.claims)} claims")

    def add_co_occurrence_edges(self):
        """Add weak entity-entity edges from shared thread participation."""
        thread_entities: Dict[str, set] = {}

        for claim in self.claims.values():
            if claim.claim_type == "ParticipatedIn" and claim.evidence:
                # evidence source_id → artifact → thread_id
                art = self.artifacts.get(claim.evidence[0].source_id)
                if art and art.thread_id:
                    if art.thread_id not in thread_entities:
                        thread_entities[art.thread_id] = set()
                    thread_entities[art.thread_id].add(claim.subject_id)

        for thread_id, entity_ids in thread_entities.items():
            eids = list(entity_ids)
            for i in range(len(eids)):
                for j in range(i+1, len(eids)):
                    n1 = f"entity/{eids[i]}"
                    n2 = f"entity/{eids[j]}"
                    if n1 in self.G and n2 in self.G:
                        if not self.G.has_edge(n1, n2):
                            self.G.add_edge(n1, n2,
                                relation="CO_OCCURS_IN",
                                thread_id=thread_id,
                                weight=0.3)

    def get_entity_context(self, entity_id: str, max_claims: int = 20) -> Dict:
        """
        Return all current claims for an entity with evidence.
        Used by retrieval layer.
        """
        node_id = f"entity/{entity_id}"
        if node_id not in self.G:
            return {}

        ent = self.entities.get(entity_id, {})
        entity_claims = []

        # Outbound claims (entity is subject)
        for _, claim_node, edge_data in self.G.out_edges(node_id, data=True):
            if not claim_node.startswith("claim/"):
                continue
            cid = claim_node.replace("claim/", "")
            claim = self.claims.get(cid)
            if not claim:
                continue

            evidence_rows = self.store.get_evidence_for_claim(cid)
            entity_claims.append({
                "claim": asdict(claim) if hasattr(claim, '__dataclass_fields__') else claim.__dict__,
                "evidence": evidence_rows[:3],
            })

        # Sort by recency and limit
        entity_claims.sort(
            key=lambda x: x["claim"].get("valid_from") or "",
            reverse=True
        )

        return {
            "entity": asdict(ent) if hasattr(ent, '__dataclass_fields__') else ent.__dict__,
            "claims": entity_claims[:max_claims],
        }

    def to_serializable(self, merge_log: Optional[MergeLog] = None) -> Dict:
        """
        Full graph export for visualization + storage.
        """
        nodes = []
        for nid, data in self.G.nodes(data=True):
            nodes.append({"id": nid, **data})

        edges = []
        for src, tgt, data in self.G.edges(data=True):
            edges.append({"source": src, "target": tgt, **data})

        return {
            "meta": {
                "exported_at": datetime.utcnow().isoformat(),
                "node_count": len(nodes),
                "edge_count": len(edges),
                "entity_count": len(self.entities),
                "claim_count": len(self.claims),
                "artifact_count": len(self.artifacts),
            },
            "nodes": nodes,
            "edges": edges,
            "entities": {k: (asdict(v) if hasattr(v, '__dataclass_fields__') else v.__dict__)
                         for k, v in self.entities.items()},
            "claims": {k: (asdict(v) if hasattr(v, '__dataclass_fields__') else v.__dict__)
                       for k, v in self.claims.items()},
            "artifacts": {k: {
                "artifact_id": v.artifact_id,
                "subject": v.subject,
                "sender": v.sender,
                "timestamp": v.timestamp,
                "thread_id": v.thread_id,
                "body": v.body[:500],
                "is_canonical": v.is_canonical,
                "dedup_group_id": v.dedup_group_id,
            } for k, v in self.artifacts.items()},
            "merge_log": merge_log.to_list() if merge_log else [],
        }

    def save(self, path: str, merge_log: Optional[MergeLog] = None):
        data = self.to_serializable(merge_log)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"[graph] Saved to {path} "
              f"({data['meta']['node_count']} nodes, {data['meta']['edge_count']} edges)")
        return data


def build_memory_graph(
    artifacts: List[Artifact],
    entities: List[Entity],
    claims: List[Claim],
    merge_log: MergeLog,
    db_path: str = "outputs/evidence.db",
    output_path: str = "outputs/memory_graph.json",
) -> Tuple["MemoryGraph", Dict]:
    """
    Main entry point. Builds and saves the memory graph.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    graph = MemoryGraph(db_path=db_path)
    graph.add_entities(entities)
    graph.add_artifacts(artifacts)
    graph.add_claims(claims)
    graph.add_co_occurrence_edges()

    data = graph.save(output_path, merge_log)
    graph.store.close()
    return graph, data
