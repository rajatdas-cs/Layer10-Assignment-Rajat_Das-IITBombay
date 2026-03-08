"""
schema.py – Layer10 Memory Ontology

Defines the typed schema for all extracted objects.
Every claim carries a required evidence pointer; no claim can exist
without a grounded source.

Versioning: each extraction run stamps schema_version on every object
so downstream consumers can handle schema drift gracefully.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Literal, Dict, Any
from datetime import datetime
import uuid

SCHEMA_VERSION = "1.2.0"

# ─────────────────────────────────────────────────────────────────
# Entity Types
# ─────────────────────────────────────────────────────────────────

EntityType = Literal[
    "Person",
    "Team",
    "Project",
    "Component",
    "Customer",
    "Organization",
    "Decision",
    "Budget",
]

@dataclass
class Entity:
    """
    A canonical entity in the memory graph.
    
    canonical_id: stable identifier surviving merges.
    aliases: all surface forms seen (email addresses, name variants).
    merged_from: ids of entities that were merged into this one (for reversibility).
    first_seen / last_seen: event time of earliest/latest evidence.
    """
    canonical_id: str
    entity_type: EntityType
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)
    merged_from: List[str] = field(default_factory=list)
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    confidence: float = 1.0

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────
# Evidence – every claim must carry at least one EvidencePointer
# ─────────────────────────────────────────────────────────────────

@dataclass
class EvidencePointer:
    """
    Immutable pointer to a specific excerpt in a source document.
    
    source_id:   message_id of the originating artifact.
    excerpt:     exact text span (≤ 300 chars) from body.
    char_start:  character offset in the normalized body.
    char_end:    character offset end.
    event_time:  the timestamp of the source message.
    ingested_at: when this evidence was ingested (validity time).
    """
    source_id: str
    excerpt: str
    char_start: int
    char_end: int
    event_time: str
    ingested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────
# Claims / Relations
# ─────────────────────────────────────────────────────────────────

ClaimType = Literal[
    "WorksOn",           # person → project
    "Manages",           # person → project/team
    "ReportsTo",         # person → person
    "Owns",              # person → project (primary owner)
    "DecidedTo",         # person/org → decision
    "AssignedTo",        # person → project/task
    "ParticipatedIn",    # person → event/thread
    "StatusChange",      # project → status value
    "BudgetChange",      # project → budget value
    "MentionedIn",       # entity → artifact (weak link)
    "Conflicts",         # claim → claim (meta-claim)
    "SupersededBy",      # claim → claim (versioning)
]

ValidityState = Literal["current", "historical", "superseded", "retracted"]

@dataclass
class Claim:
    """
    A typed, grounded assertion about entities.
    
    subject_id / object_id: canonical entity ids (or literal values).
    validity:  current / historical / superseded / retracted.
    valid_from / valid_until: validity time window.
    evidence:  list of EvidencePointers (≥ 1 required).
    superseded_by: id of the claim that replaced this one.
    """
    claim_id: str
    claim_type: ClaimType
    subject_id: str
    object_id: str              # entity id OR string literal (e.g. "$150M", "In Progress")
    object_is_literal: bool = False
    validity: ValidityState = "current"
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    evidence: List[EvidencePointer] = field(default_factory=list)
    confidence: float = 1.0
    superseded_by: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    extraction_model: str = "rule_based_v1"

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


# ─────────────────────────────────────────────────────────────────
# Artifacts – normalized representations of source documents
# ─────────────────────────────────────────────────────────────────

@dataclass
class Artifact:
    """
    Normalized form of a source document (email, Slack message, ticket).
    
    artifact_id:      stable fingerprint (content hash of key fields).
    dedup_group_id:   group id shared by near-duplicate artifacts.
    is_canonical:     True if this is the chosen representative of a dedup group.
    """
    artifact_id: str
    source_type: Literal["email", "slack", "jira", "doc"] = "email"
    subject: str = ""
    sender: str = ""
    recipients: List[str] = field(default_factory=list)
    body: str = ""
    timestamp: str = ""
    thread_id: Optional[str] = None
    folder: Optional[str] = None
    dedup_group_id: Optional[str] = None
    is_canonical: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)
    ingested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────
# Memory Graph node/edge wrappers
# ─────────────────────────────────────────────────────────────────

@dataclass
class GraphNode:
    node_id: str
    node_type: Literal["Entity", "Claim", "Artifact"]
    data: Dict[str, Any] = field(default_factory=dict)

@dataclass
class GraphEdge:
    edge_id: str
    source_node: str
    target_node: str
    relation: str
    weight: float = 1.0
    data: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────
# Extraction result bundle
# ─────────────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    artifact: Artifact
    entities: List[Entity]
    claims: List[Claim]
    extraction_model: str
    extraction_time: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    schema_version: str = SCHEMA_VERSION
    quality_flags: List[str] = field(default_factory=list)  # e.g. ["low_confidence_entity"]
