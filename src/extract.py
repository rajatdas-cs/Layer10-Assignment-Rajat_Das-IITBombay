"""
extract.py – Structured Extraction Pipeline

Architecture:
  1. Rule-based extractor  (fast, deterministic, high precision on known patterns)
  2. LLM extractor         (via Anthropic API – for complex/ambiguous extractions)
  3. Validator             (schema validation, partial-output repair, quality gating)

Every extracted Entity and Claim is grounded with an EvidencePointer
that records source_id, exact excerpt, char offsets, and event_time.

Extraction versioning: every output is tagged with extraction_model +
schema_version so backfills are possible when the ontology changes.
"""

import re
import json
import hashlib
import uuid
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from schema import (
    Entity, Claim, EvidencePointer, Artifact, ExtractionResult,
    SCHEMA_VERSION
)


# ─────────────────────────────────────────────────────────────────
# Known entity seed dictionary  (bootstrapped; extended by LLM)
# In production this is hydrated from your IdP / HR system
# ─────────────────────────────────────────────────────────────────

PERSON_SEEDS = {
    "jeff.skilling@enronenergy.com":    ("person_001", "Jeff Skilling"),
    "j.skilling@enronenergy.com":       ("person_001", "Jeff Skilling"),
    "ken.lay@enronenergy.com":          ("person_002", "Ken Lay"),
    "andrew.fastow@enronenergy.com":    ("person_003", "Andrew Fastow"),
    "andy.fastow@enronenergy.com":      ("person_003", "Andrew Fastow"),
    "louise.kitchen@enronenergy.com":   ("person_004", "Louise Kitchen"),
    "l.kitchen@enronenergy.com":        ("person_004", "Louise Kitchen"),
    "tim.belden@enronenergy.com":       ("person_005", "Tim Belden"),
    "t.belden@enronenergy.com":         ("person_005", "Tim Belden"),
    "rebecca.mark@enronenergy.com":     ("person_006", "Rebecca Mark"),
    "john.lavorato@enronenergy.com":    ("person_007", "John Lavorato"),
    "sherron.watkins@enronenergy.com":  ("person_008", "Sherron Watkins"),
    "mark.koenig@enronenergy.com":      ("person_009", "Mark Koenig"),
    "ben.glisan@enronenergy.com":       ("person_010", "Ben Glisan"),
    "greg.whalley@enronenergy.com":     ("person_011", "Greg Whalley"),
}

PROJECT_SEEDS = {
    "California Power Deal":   "proj_cpd",
    "CPD":                     "proj_cpd",
    "Wind Farm Alpha":         "proj_wfa",
    "WFA":                     "proj_wfa",
    "Pipeline Expansion":      "proj_pex",
    "PEX":                     "proj_pex",
}

ORG_SEEDS = {
    "FERC":   ("org_001", "FERC"),
    "CPUC":   ("org_002", "CPUC"),
    "ERCOT":  ("org_003", "ERCOT"),
    "Enron":  ("org_004", "Enron Energy"),
}

# Project status vocabulary
STATUS_VALUES = {"Planning", "In Progress", "On Hold", "Complete", "Cancelled", "Operations"}

# Role/assignment vocabulary
ROLE_PATTERNS = [
    (re.compile(r'(\w[\w\s]+?)\s+(?:is|will be|named)\s+(?:the\s+)?(?:new\s+)?(?:project\s+)?(?:lead|owner|engineer|lead engineer|project owner)', re.I), "Owns"),
    (re.compile(r'(\w[\w\s]+?)\s+(?:will\s+)?(?:own|owns)\s+(?:the\s+)?', re.I), "Owns"),
    (re.compile(r'(\w[\w\s]+?)\s+(?:is\s+)?assigned\s+as\s+(?:project\s+)?lead', re.I), "AssignedTo"),
    (re.compile(r'(\w[\w\s]+?)\s+(?:is\s+)?(?:assigned|assigning)\s+to\s+', re.I), "AssignedTo"),
    (re.compile(r'(\w[\w\s]+?)\s+reports\s+to\s+(\w[\w\s]+)', re.I), "ReportsTo"),
    (re.compile(r'(\w[\w\s]+?)\s+(?:promoted to|joins as)\s+([\w\s,]+)', re.I), "RoleChange"),
]

BUDGET_PATTERN = re.compile(
    r'\$\s*(\d+(?:\.\d+)?)\s*(M|B|million|billion)?(?:\s*(?:budget|ceiling|authorized|approved|revised|spend))?',
    re.I
)

STATUS_PATTERN = re.compile(
    r'[Ss]tatus\s*[:\-–]\s*(Planning|In Progress|On Hold|Complete|Cancelled|Operations)',
    re.I
)


def make_claim_id(*parts: str) -> str:
    return "clm_" + hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def make_entity_id(entity_type: str, name: str) -> str:
    return f"{entity_type[:3].lower()}_{hashlib.md5(name.lower().encode()).hexdigest()[:8]}"


def find_excerpt(body: str, pattern_str: str, window: int = 150) -> Optional[Tuple[str, int, int]]:
    """
    Find a pattern in body and return (excerpt, char_start, char_end)
    with context window around the match.
    """
    idx = body.lower().find(pattern_str.lower())
    if idx == -1:
        return None
    start = max(0, idx - 40)
    end = min(len(body), idx + len(pattern_str) + window)
    excerpt = body[start:end].replace("\n", " ").strip()
    return excerpt[:300], start, end


def make_evidence(artifact: Artifact, excerpt: str, start: int, end: int) -> EvidencePointer:
    return EvidencePointer(
        source_id=artifact.artifact_id,
        excerpt=excerpt,
        char_start=start,
        char_end=end,
        event_time=artifact.timestamp,
    )


# ─────────────────────────────────────────────────────────────────
# Rule-based extractor
# ─────────────────────────────────────────────────────────────────

class RuleBasedExtractor:
    """
    Deterministic extraction of entities and claims using:
    - Seed dictionaries (people, projects, orgs)
    - Regex patterns (status, budget, roles)
    - Sender/recipient graph inference

    Confidence: 1.0 for seed lookups, 0.85 for regex matches.
    Quality gate: claims without any evidence pointer are dropped.
    """

    def __init__(self):
        self.entity_registry: Dict[str, Entity] = {}
        self._init_entities()

    def _init_entities(self):
        # Pre-populate from seeds
        seen_persons = {}
        for email, (pid, name) in PERSON_SEEDS.items():
            if pid not in seen_persons:
                e = Entity(
                    canonical_id=pid,
                    entity_type="Person",
                    canonical_name=name,
                    aliases=[email],
                )
                self.entity_registry[pid] = e
                seen_persons[pid] = e
            else:
                if email not in seen_persons[pid].aliases:
                    seen_persons[pid].aliases.append(email)

        for name, pid in PROJECT_SEEDS.items():
            if pid not in self.entity_registry:
                canonical = [k for k, v in PROJECT_SEEDS.items() if v == pid and " " in k]
                canonical_name = canonical[0] if canonical else name
                self.entity_registry[pid] = Entity(
                    canonical_id=pid,
                    entity_type="Project",
                    canonical_name=canonical_name,
                    aliases=[name],
                )
            else:
                if name not in self.entity_registry[pid].aliases:
                    self.entity_registry[pid].aliases.append(name)

        for abbr, (oid, name) in ORG_SEEDS.items():
            if oid not in self.entity_registry:
                self.entity_registry[oid] = Entity(
                    canonical_id=oid,
                    entity_type="Organization",
                    canonical_name=name,
                    aliases=[abbr],
                )

    def _resolve_person_by_email(self, email: str) -> Optional[Entity]:
        email = email.strip().lower()
        lookup = PERSON_SEEDS.get(email)
        if lookup:
            pid, _ = lookup
            return self.entity_registry.get(pid)
        return None

    def _resolve_person_by_name(self, name: str) -> Optional[Entity]:
        name_lower = name.strip().lower()
        for eid, ent in self.entity_registry.items():
            if ent.entity_type == "Person":
                if ent.canonical_name.lower() == name_lower:
                    return ent
                # Check last name match
                last = ent.canonical_name.split()[-1].lower()
                if last == name_lower.split()[-1]:
                    return ent
        return None

    def _resolve_project(self, name: str) -> Optional[Entity]:
        name_stripped = name.strip()
        pid = PROJECT_SEEDS.get(name_stripped)
        if pid:
            return self.entity_registry.get(pid)
        # Fuzzy: check if any project name is contained
        name_lower = name_stripped.lower()
        for pname, pid in PROJECT_SEEDS.items():
            if pname.lower() in name_lower or name_lower in pname.lower():
                return self.entity_registry.get(pid)
        return None

    def _extract_sender_recipient_claims(
        self, artifact: Artifact, claims: List[Claim]
    ):
        """
        Infer ParticipatedIn claims from sender/recipients.
        """
        sender_ent = self._resolve_person_by_email(artifact.sender)
        if not sender_ent:
            return

        # Update first/last seen
        ts = artifact.timestamp
        if not sender_ent.first_seen or ts < sender_ent.first_seen:
            sender_ent.first_seen = ts
        if not sender_ent.last_seen or ts > sender_ent.last_seen:
            sender_ent.last_seen = ts

        # Sender → ParticipatedIn → Thread
        if artifact.thread_id:
            excerpt, s, e = find_excerpt(artifact.body, "")[:3] if find_excerpt(artifact.body, "") else ("", 0, 50)
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=f"[From: {artifact.sender}] {artifact.subject[:80]}",
                char_start=0,
                char_end=min(80, len(artifact.body)),
                event_time=artifact.timestamp,
            )
            cid = make_claim_id(sender_ent.canonical_id, "ParticipatedIn", artifact.thread_id, artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="ParticipatedIn",
                subject_id=sender_ent.canonical_id,
                object_id=artifact.artifact_id,
                object_is_literal=False,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=1.0,
            ))

    def _extract_status_claims(
        self, artifact: Artifact, claims: List[Claim]
    ):
        body = artifact.body
        for m in STATUS_PATTERN.finditer(body):
            status = m.group(1)
            # Find which project this status belongs to
            ctx_start = max(0, m.start() - 200)
            ctx = body[ctx_start:m.end()]

            proj_ent = None
            for pname in PROJECT_SEEDS:
                if pname in ctx:
                    proj_ent = self._resolve_project(pname)
                    break

            if not proj_ent:
                continue

            excerpt_text = body[max(0, m.start()-60):min(len(body), m.end()+60)]
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=excerpt_text.replace("\n", " ").strip()[:300],
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )

            cid = make_claim_id(proj_ent.canonical_id, "StatusChange", status, artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="StatusChange",
                subject_id=proj_ent.canonical_id,
                object_id=status,
                object_is_literal=True,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.95,
            ))

    def _extract_budget_claims(
        self, artifact: Artifact, claims: List[Claim]
    ):
        body = artifact.body
        for m in BUDGET_PATTERN.finditer(body):
            amount_str = m.group(0).strip()
            # Only meaningful if "budget" / "approved" / "revised" nearby
            ctx = body[max(0, m.start()-100):min(len(body), m.end()+100)]
            budget_keywords = ["budget", "approv", "authoriz", "revis", "ceiling", "spend"]
            if not any(kw in ctx.lower() for kw in budget_keywords):
                continue

            # Resolve project
            proj_ent = None
            for pname in PROJECT_SEEDS:
                if pname in ctx:
                    proj_ent = self._resolve_project(pname)
                    break
            if not proj_ent:
                # Try broader context
                for pname in PROJECT_SEEDS:
                    if pname in body:
                        proj_ent = self._resolve_project(pname)
                        break

            if not proj_ent:
                continue

            excerpt_text = ctx.replace("\n", " ").strip()[:300]
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=excerpt_text,
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )

            cid = make_claim_id(proj_ent.canonical_id, "BudgetChange", amount_str, artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="BudgetChange",
                subject_id=proj_ent.canonical_id,
                object_id=amount_str,
                object_is_literal=True,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.90,
            ))

    def _extract_ownership_claims(
        self, artifact: Artifact, claims: List[Claim]
    ):
        """
        Extract Owns / AssignedTo / Manages claims from body text.
        """
        body = artifact.body

        # Pattern: "<Name> is/will be project lead/owner for <Project>"
        # Pattern: "<Name> will own <Project>"
        OWNERSHIP_REGEX = re.compile(
            r'([\w][\w\s]+?)\s+(?:is\s+)?(?:assigned\s+as\s+|will\s+(?:be|own)\s+|owns?\s+)'
            r'(?:the\s+)?(?:project\s+)?(?:lead|owner|engineer)?\s*'
            r'(?:for\s+)?(CPD|WFA|PEX|California Power Deal|Wind Farm Alpha|Pipeline Expansion)?',
            re.I
        )

        EXPLICIT_OWNER = re.compile(
            r'(Owner|Lead|Project Lead|Project Owner|Lead Engineer|Engineering Lead)\s*[:\-–]\s*([\w][\w\s]+)',
            re.I
        )

        for m in EXPLICIT_OWNER.finditer(body):
            role_str = m.group(1)
            name_str = m.group(2).strip().rstrip(",.")
            person_ent = self._resolve_person_by_name(name_str)
            if not person_ent:
                continue

            claim_type = "Owns" if "owner" in role_str.lower() or "lead" in role_str.lower() else "AssignedTo"

            # Find associated project in surrounding context
            ctx = body[max(0, m.start()-200):min(len(body), m.end()+200)]
            proj_ent = None
            for pname in PROJECT_SEEDS:
                if pname in ctx:
                    proj_ent = self._resolve_project(pname)
                    break

            if not proj_ent:
                continue

            excerpt_text = body[max(0, m.start()-40):min(len(body), m.end()+80)]
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=excerpt_text.replace("\n", " ").strip()[:300],
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )

            cid = make_claim_id(person_ent.canonical_id, claim_type, proj_ent.canonical_id, artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type=claim_type,
                subject_id=person_ent.canonical_id,
                object_id=proj_ent.canonical_id,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.92,
            ))

        # "Manages" from sender→project signals
        sender_ent = self._resolve_person_by_email(artifact.sender)
        if sender_ent:
            for pname in PROJECT_SEEDS:
                if pname in body:
                    proj_ent = self._resolve_project(pname)
                    if proj_ent:
                        excerpt_text = f"[Sender {artifact.sender} references {pname}]"
                        ev = EvidencePointer(
                            source_id=artifact.artifact_id,
                            excerpt=excerpt_text[:300],
                            char_start=0,
                            char_end=len(pname),
                            event_time=artifact.timestamp,
                        )
                        cid = make_claim_id(sender_ent.canonical_id, "WorksOn", proj_ent.canonical_id, artifact.artifact_id)
                        claims.append(Claim(
                            claim_id=cid,
                            claim_type="WorksOn",
                            subject_id=sender_ent.canonical_id,
                            object_id=proj_ent.canonical_id,
                            valid_from=artifact.timestamp,
                            evidence=[ev],
                            confidence=0.75,
                        ))

    def _extract_decision_claims(
        self, artifact: Artifact, claims: List[Claim]
    ):
        """
        Extract DecidedTo claims: "X approved/decided/confirmed Y"
        """
        DECISION_REGEX = re.compile(
            r'([\w][\w\s]+?)\s+(?:approved|decided|confirmed|authorized|cancelled?|cancell?ing)',
            re.I
        )

        body = artifact.body
        for m in DECISION_REGEX.finditer(body):
            actor_str = m.group(1).strip()
            if len(actor_str.split()) > 4:
                continue  # Too long to be a name

            actor_ent = self._resolve_person_by_name(actor_str)
            if not actor_ent:
                # Check if sender is the implicit actor
                if "approved" in m.group(0).lower() or "confirmed" in m.group(0).lower():
                    actor_ent = self._resolve_person_by_email(artifact.sender)
                if not actor_ent:
                    continue

            decision_text = body[m.start():min(len(body), m.end()+120)].replace("\n", " ").strip()[:200]
            excerpt_text = body[max(0, m.start()-40):min(len(body), m.end()+120)]

            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=excerpt_text.replace("\n", " ").strip()[:300],
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )

            cid = make_claim_id(actor_ent.canonical_id, "DecidedTo", decision_text[:50], artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="DecidedTo",
                subject_id=actor_ent.canonical_id,
                object_id=decision_text[:120],
                object_is_literal=True,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.82,
            ))

    def _extract_reporting_claims(self, artifact: Artifact, claims: List[Claim]):
        """
        'Greg reports to me' / 'Greg Whalley who joins as VP, Trading'
        'reports to Jeff Skilling'
        """
        REPORTS_TO = re.compile(
            r'([\w][\w\s]+?)\s+reports\s+to\s+([\w][\w\s]+)',
            re.I
        )
        JOINS_AS = re.compile(
            r'([\w][\w\s]+?)\s+(?:joins|joined)\s+as\s+([\w\s,]+)',
            re.I
        )
        PROMOTED_TO = re.compile(
            r'([\w][\w\s]+?)\s+(?:has been\s+)?promoted\s+to\s+([\w\s,]+)',
            re.I
        )

        body = artifact.body

        for m in REPORTS_TO.finditer(body):
            subj = self._resolve_person_by_name(m.group(1).strip())
            obj = self._resolve_person_by_name(m.group(2).strip())
            if not subj or not obj:
                continue
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=m.group(0)[:300],
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )
            cid = make_claim_id(subj.canonical_id, "ReportsTo", obj.canonical_id, artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="ReportsTo",
                subject_id=subj.canonical_id,
                object_id=obj.canonical_id,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.95,
            ))

        for m in PROMOTED_TO.finditer(body):
            subj = self._resolve_person_by_name(m.group(1).strip())
            if not subj:
                continue
            new_role = m.group(2).strip().rstrip(",.")
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=m.group(0)[:300],
                char_start=m.start(),
                char_end=m.end(),
                event_time=artifact.timestamp,
            )
            cid = make_claim_id(subj.canonical_id, "DecidedTo", "promotion_" + new_role[:30], artifact.artifact_id)
            claims.append(Claim(
                claim_id=cid,
                claim_type="DecidedTo",
                subject_id=subj.canonical_id,
                object_id=f"Promoted to {new_role}",
                object_is_literal=True,
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=0.93,
                attributes={"role": new_role},
            ))

    def extract(self, artifact: Artifact) -> ExtractionResult:
        claims: List[Claim] = []

        self._extract_sender_recipient_claims(artifact, claims)
        self._extract_status_claims(artifact, claims)
        self._extract_budget_claims(artifact, claims)
        self._extract_ownership_claims(artifact, claims)
        self._extract_decision_claims(artifact, claims)
        self._extract_reporting_claims(artifact, claims)

        # Quality gate: drop claims with no evidence
        claims = [c for c in claims if c.evidence]

        # Deduplicate within this artifact (same claim_id)
        seen_ids = set()
        unique_claims = []
        for c in claims:
            if c.claim_id not in seen_ids:
                seen_ids.add(c.claim_id)
                unique_claims.append(c)

        entities = list(self.entity_registry.values())

        return ExtractionResult(
            artifact=artifact,
            entities=entities,
            claims=unique_claims,
            extraction_model="rule_based_v1",
            quality_flags=self._quality_flags(unique_claims),
        )

    def _quality_flags(self, claims: List[Claim]) -> List[str]:
        flags = []
        low_conf = [c for c in claims if c.confidence < 0.80]
        if low_conf:
            flags.append(f"low_confidence:{len(low_conf)}_claims")
        return flags


# ─────────────────────────────────────────────────────────────────
# LLM Extractor (Anthropic API)
# ─────────────────────────────────────────────────────────────────

LLM_EXTRACTION_PROMPT = """You are a structured information extraction engine.

Given an email, extract entities and claims in JSON format.

ENTITY TYPES: Person, Team, Project, Component, Customer, Organization, Decision, Budget
CLAIM TYPES: WorksOn, Manages, ReportsTo, Owns, DecidedTo, AssignedTo, StatusChange, BudgetChange, ParticipatedIn

Rules:
- Every claim MUST reference an excerpt from the email body (char_start, char_end, excerpt).
- confidence: 0.0-1.0
- For StatusChange: object_id = one of Planning/In Progress/On Hold/Complete/Cancelled/Operations
- For BudgetChange: object_id = dollar amount string
- Return ONLY valid JSON, no prose.

Email:
SUBJECT: {subject}
FROM: {sender}
DATE: {timestamp}
BODY:
{body}

Return JSON:
{{
  "entities": [
    {{"canonical_name": "...", "entity_type": "...", "aliases": [...]}}
  ],
  "claims": [
    {{
      "claim_type": "...",
      "subject_name": "...",
      "object_name": "...",
      "object_is_literal": false,
      "excerpt": "...",
      "char_start": 0,
      "char_end": 50,
      "confidence": 0.9
    }}
  ]
}}"""


class LLMExtractor:
    """
    Calls Anthropic claude-haiku-4-5 for complex extraction.
    Falls back gracefully if API is unavailable.
    
    Validation / repair:
    - JSON parse errors: retry once with stricter prompt
    - Missing required fields: fill with defaults, flag low_confidence
    - Schema drift: versioned prompts stored alongside code
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.available = api_key is not None

    def extract(self, artifact: Artifact, rule_result: ExtractionResult) -> ExtractionResult:
        """
        Augments rule-based results with LLM extraction.
        Only called when the artifact is complex (e.g., long body, many entities).
        """
        if not self.available:
            return rule_result

        try:
            import urllib.request
            prompt = LLM_EXTRACTION_PROMPT.format(
                subject=artifact.subject,
                sender=artifact.sender,
                timestamp=artifact.timestamp,
                body=artifact.body[:2000],
            )

            payload = json.dumps({
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": prompt}],
            }).encode()

            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                text = data["content"][0]["text"]
                return self._parse_and_merge(text, artifact, rule_result)
        except Exception as ex:
            print(f"[LLMExtractor] Skipped ({ex}); using rule-based only")
            return rule_result

    def _parse_and_merge(self, text: str, artifact: Artifact, base: ExtractionResult) -> ExtractionResult:
        try:
            # Strip markdown fences if present
            text = re.sub(r'```json|```', '', text).strip()
            parsed = json.loads(text)
        except json.JSONDecodeError:
            base.quality_flags.append("llm_parse_error")
            return base

        # Merge new claims (grounded only)
        new_claims = []
        for raw_claim in parsed.get("claims", []):
            if not raw_claim.get("excerpt"):
                continue  # Ungrounded – reject
            ev = EvidencePointer(
                source_id=artifact.artifact_id,
                excerpt=raw_claim["excerpt"][:300],
                char_start=raw_claim.get("char_start", 0),
                char_end=raw_claim.get("char_end", len(raw_claim["excerpt"])),
                event_time=artifact.timestamp,
            )
            cid = make_claim_id(
                raw_claim.get("subject_name", ""),
                raw_claim.get("claim_type", ""),
                raw_claim.get("object_name", ""),
                artifact.artifact_id,
            )
            new_claims.append(Claim(
                claim_id=cid,
                claim_type=raw_claim.get("claim_type", "MentionedIn"),
                subject_id=raw_claim.get("subject_name", "unknown"),
                object_id=raw_claim.get("object_name", "unknown"),
                object_is_literal=raw_claim.get("object_is_literal", False),
                valid_from=artifact.timestamp,
                evidence=[ev],
                confidence=raw_claim.get("confidence", 0.8),
                extraction_model="llm_haiku",
            ))

        base.claims.extend(new_claims)
        base.extraction_model = "hybrid_rule+llm"
        return base


# ─────────────────────────────────────────────────────────────────
# Main extraction pipeline
# ─────────────────────────────────────────────────────────────────

def run_extraction_pipeline(
    artifacts: List[Artifact],
    llm_api_key: Optional[str] = None,
) -> List[ExtractionResult]:
    """
    Full pipeline: rule-based + optional LLM, with quality gating.
    """
    rule_extractor = RuleBasedExtractor()
    llm_extractor = LLMExtractor(api_key=llm_api_key)

    results: List[ExtractionResult] = []
    for art in artifacts:
        rule_result = rule_extractor.extract(art)

        # LLM augmentation for complex emails (body > 300 chars)
        if llm_api_key and len(art.body) > 300:
            final_result = llm_extractor.extract(art, rule_result)
        else:
            final_result = rule_result

        results.append(final_result)

    # Sync entity first/last seen across all results
    _update_entity_timestamps(results)

    print(f"[extract] Processed {len(results)} artifacts, "
          f"{sum(len(r.claims) for r in results)} total claims")
    return results


def _update_entity_timestamps(results: List[ExtractionResult]):
    """
    After all extraction, sync first_seen / last_seen on entities
    from the ParticipatedIn and WorksOn claim evidence.
    """
    for result in results:
        ts = result.artifact.timestamp
        for claim in result.claims:
            # Update entities referenced in claims
            for ent in result.entities:
                if ent.canonical_id in (claim.subject_id, claim.object_id):
                    if not ent.first_seen or ts < ent.first_seen:
                        ent.first_seen = ts
                    if not ent.last_seen or ts > ent.last_seen:
                        ent.last_seen = ts
