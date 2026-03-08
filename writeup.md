# Layer10 Take-Home: Grounded Long-Term Memory

## Overview

This submission implements a full grounded memory pipeline on a synthetic corpus modeled after the Enron email dataset. The corpus covers three concurrent projects—**California Power Deal (CPD)**, **Wind Farm Alpha (WFA)**, and **Pipeline Expansion (PEX)**—with deliberate inclusion of decision reversals, budget revisions, identity aliases, forwarded duplicates, and authority conflicts.

---

## 1. Corpus

**Source**: Synthetic corpus (`corpus/sample_emails.jsonl`), modeled structurally after the CMU Enron dataset. 34 emails, 20 threads, 11 distinct senders across 3 projects.

**To use the real Enron dataset**:
```bash
wget https://www.cs.cmu.edu/~./enron/enron_mail_20150507.tar.gz
tar -xzf enron_mail_20150507.tar.gz
python pipeline.py --corpus maildir  # adapt ingest.py for the mbox format
```

**Designed to stress-test**:
- Forward/quoting chains (same fact restated in 3+ messages)
- Identity aliases: `jeff.skilling@` ↔ `j.skilling@`, `andrew.fastow@` ↔ `andy.fastow@`
- Budget revisions: CPD $120M → $150M → cancelled; WFA $85M → $95M; PEX $60M → $66M
- Status chains: WFA Planning → In Progress → Complete; CPD Planning → On Hold → Cancelled
- Decision reversals: PEX put On Hold then reinstated; CPD owner reassigned twice
- Cross-posting: `WFA budget approved` sent to two distribution lists within 5 minutes

---

## 2. Ontology / Schema

Defined in `src/schema.py`. The schema is Pydantic-compatible dataclasses for serialization + validation.

### Entity Types

| Type | Examples | Notes |
|------|----------|-------|
| `Person` | Jeff Skilling, Louise Kitchen | Resolved across email aliases |
| `Project` | CPD, WFA, PEX | Resolved across abbreviations |
| `Organization` | FERC, ERCOT, CPUC | External entities |
| `Team` | West Coast trading desk | Groups within org |
| `Budget` | Budget records | Can be promoted from literals |
| `Decision` | Board authorizations | Explicit decision events |

### Claim Types

| Type | Semantics |
|------|-----------|
| `WorksOn` | Person contributes to project |
| `Manages` | Person has management authority over project/team |
| `ReportsTo` | Organizational hierarchy |
| `Owns` | Primary accountability for a project |
| `AssignedTo` | Formal task assignment |
| `DecidedTo` | Named decision maker + decision content |
| `StatusChange` | Project state transition (typed vocabulary) |
| `BudgetChange` | Authorized budget amount |
| `ParticipatedIn` | Person ↔ artifact (weak, derived from sender field) |
| `Conflicts` | Meta-claim: two current claims with same type+subject but different values |
| `SupersededBy` | Versioning edge: old claim → replacement claim |

### Grounding Contract

Every `Claim` requires ≥1 `EvidencePointer` containing:
- `source_id`: artifact_id of the email
- `excerpt`: raw text span ≤300 chars
- `char_start`, `char_end`: character offsets in the normalized body
- `event_time`: ISO timestamp of the source message
- `ingested_at`: when this evidence was ingested (validity time)

No claim can exist without a grounded evidence pointer. The extraction pipeline drops any claim whose `evidence` list is empty.

---

## 3. Extraction Pipeline

`src/extract.py`

### Hybrid architecture

```
Artifact
  │
  ├─► RuleBasedExtractor
  │     ├─ Seed dictionary lookup (persons, projects, orgs)
  │     ├─ STATUS_PATTERN regex → StatusChange claims
  │     ├─ BUDGET_PATTERN regex → BudgetChange claims
  │     ├─ EXPLICIT_OWNER regex → Owns / AssignedTo claims
  │     ├─ REPORTS_TO / PROMOTED_TO → ReportsTo / DecidedTo
  │     └─ Sender/recipient inference → WorksOn / ParticipatedIn
  │
  └─► LLMExtractor (claude-haiku; optional; augments rule results)
        ├─ Structured JSON prompt with schema description
        ├─ Grounding validation: rejects ungrounded claims
        └─ Fallback: returns rule-based result if API unavailable
```

### Validation and repair

- **JSON parse errors**: Stripped markdown fences, retry with stricter prompt
- **Missing required fields**: Filled with defaults; `low_confidence` flag added
- **Ungrounded LLM claims**: Hard-rejected if `excerpt` is empty
- **Confidence thresholds**: Seed lookups = 1.0, regex matches = 0.85–0.95, LLM extractions = model-reported confidence floored at 0.7

### Versioning

Every extraction result carries `extraction_model` + `schema_version` on each object. When the ontology changes (e.g., adding a new ClaimType), backfill is a pipeline re-run with the new schema version: the dedup layer identifies superseded claims via the fingerprint system and creates migration edges automatically.

### Quality gates

- Ungrounded claims → dropped before leaving extractor
- Low-confidence claims < 0.70 → flagged in `quality_flags` for human review
- Per-artifact `quality_flags` list surfaced in `extraction_results.json`
- In production: add a human-review queue for `quality_flags` before graduating claims to durable memory

---

## 4. Deduplication and Canonicalization

`src/dedup.py`

### Level 1 – Artifact dedup (near-duplicate messages)

**Method**: Character 4-shingles + Jaccard similarity. Threshold: 0.85.

The two `WFA budget approved` emails sent within 5 minutes to different DLs score Jaccard ≈ 0.87 and are correctly grouped. The canonical representative is the earliest in each group.

**Reversibility**: `MergeLog` records every merge with `kept_id`, `merged_ids`, `reason`, `similarity`, and timestamp. Unmerging = filter `merge_log.json` for `merge_type=artifact` and restore `is_canonical=True` on merged items.

### Level 2 – Entity canonicalization

**Method**: 
1. Alias set intersection (email address → canonical person via `PERSON_SEEDS` dict)
2. Levenshtein similarity ≥ 0.88 for new entities surfaced by LLM
3. Same last name + same domain → high-confidence merge

`jeff.skilling@enronenergy.com` and `j.skilling@enronenergy.com` are resolved to `person_001 / Jeff Skilling` via the seed dictionary. The seeds are bootstrapped from HR/IdP in production.

**Renames**: If a person's canonical name changes (e.g., after marriage), a new entity record is created with the old name in `aliases` and a `SupersededBy` edge pointing to the new record. No history is lost.

**Collisions**: If two distinct people share a last name, the conflict is surfaced as a `quality_flag` for human resolution before merging.

### Level 3 – Claim dedup and versioning

**Fingerprint**:
- `StatusChange` / `BudgetChange`: `{claim_type}|{subject_id}` — groups all state transitions for one entity together
- All other types: `{claim_type}|{subject_id}|{object_normalized}` — only identical facts are merged

**Versioning chain** (time-ordered within each group):
```
StatusChange|proj_cpd  →  Planning (valid 2001-09-01 → 2001-09-22)
                        →  On Hold  (valid 2001-09-22 → 2001-10-05)
                        →  Cancelled (valid 2001-10-05 → present)  ← current
```

**Conflict detection**: If two current claims share the same fingerprint but different `object_id`, a `Conflicts` meta-claim is generated pointing to both. The earlier claim is not silently overwritten—it remains with `validity=historical` and `superseded_by` pointing to the new claim.

**Evidence merging**: When the same fact is stated in multiple messages (e.g., `$150M` budget confirmed in 3 emails), the claims are merged into one with the union of evidence pointers. All supporting sources are retained.

---

## 5. Memory Graph Design

`src/graph_builder.py`

### Storage stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Graph structure | NetworkX `DiGraph` (→ JSON) | Fast traversal, centrality, path queries |
| Evidence store | SQLite (`evidence.db`) | O(1) source retrieval by claim_id or artifact_id |
| Serialization | `memory_graph.json` | Portable snapshot for visualization + versioned replay |

### Node types

- `entity/<canonical_id>` — Person, Project, Org etc.
- `claim/<claim_id>` — Typed assertion with validity window
- `artifact/<artifact_id>` — Source document (canonical only)

### Edge semantics

| Edge | Direction | Meaning |
|------|-----------|---------|
| `SUBJECT_OF` | entity → claim | entity is the subject of the claim |
| `OBJECT_OF` | claim → entity | entity is the non-literal object |
| `SUPPORTED_BY` | claim → artifact | grounding link (with excerpt) |
| `SUPERSEDED_BY` | claim → claim | version chain |
| `CO_OCCURS_IN` | entity ↔ entity | weak: appeared in same thread |

### Time semantics

- **Event time** (`valid_from` on claim) = timestamp of the source email. This is the ground truth ordering.
- **Validity window** = [`valid_from`, `valid_until`]. `valid_until=None` means "currently believed true."
- **Ingestion time** (`ingested_at` on evidence) = when the pipeline ran. Used to detect stale extractions.
- **"Current" resolution**: a claim is `current` iff `validity == "current"` and it has not been superseded.

### Incremental ingestion

The pipeline is idempotent: artifact `artifact_id` is a content hash of `(sender, subject, date)`, so re-ingesting the same email is a no-op (SQLite `INSERT OR REPLACE` + graph node `add_node` is idempotent).

**Edits**: If an email is edited (rare in email, common in Slack/Jira), the new version creates a new artifact_id with `ingested_at` updated. Claims from the old version get `validity=historical`, `valid_until=new_event_time`. The graph retains both versions.

**Deletions / redactions**: Mark the artifact as `is_canonical=False` in the DB and set `validity=retracted` on all claims supported solely by that artifact. Claims supported by multiple artifacts are downgraded to their next-best evidence pointer. No hard deletes—the system maintains a complete audit trail.

### Permissions (conceptual)

In production, each `Artifact` carries `{folder, sender, acl_tags}`. Every graph query is wrapped by:

```python
def access_filter(node, user_acl):
    if node.node_type == 'Artifact':
        return artifact_accessible(node.artifact_id, user_acl)
    if node.node_type == 'Claim':
        # Accessible if at least one supporting artifact is accessible
        return any(artifact_accessible(ev.source_id, user_acl) for ev in node.evidence)
    if node.node_type == 'Entity':
        # Accessible if any claim about them is accessible
        return any(access_filter(c, user_acl) for c in entity_claims(node))
```

This prevents a user from seeing a fact derived entirely from sources they cannot read, while still allowing them to see facts corroborated by accessible sources.

### Observability

Recommended metrics for production:
- `extraction.claims_per_artifact` (histogram) — sudden drop = parsing regression
- `extraction.confidence_p50` (gauge) — degradation signals prompt/model drift
- `dedup.merge_rate_entity` — spike = identity explosion (bad alias resolution)
- `dedup.conflict_rate` — sustained high = data quality issue in source
- `graph.historical_ratio` — should trend upward over time as facts change
- `retrieval.unmatched_entity_rate` — high = ontology gap, missing seeds

---

## 6. Retrieval

`src/retrieval.py`

### Query → context pack pipeline

```
Question
  │
  ├─► Entity linking  (name/alias substring + token overlap against entity index)
  ├─► Claim type hint (regex keyword → StatusChange / BudgetChange / Owns etc.)
  │
  ├─► Graph traversal  (entity → all claims of hinted type → evidence)
  │
  ├─► TF-IDF fallback  (if no entity matched: cosine similarity over artifact bodies)
  │
  └─► ContextPack assembly
        ├─ evidence_items: ranked by (confidence + recency_boost), capped at 10
        ├─ current_facts: claims with validity="current"
        ├─ historical_facts: claims with validity="historical"
        ├─ conflicts: same-type-subject pairs with different values
        └─ grounding_summary: provenance narrative
```

### Ambiguity handling

- **Multiple matching entities**: All are included, ranked by graph centrality
- **Conflicting values**: Both the current and historical claims are surfaced, each with their own evidence and timestamp, labeled explicitly
- **No entity match**: TF-IDF retrieval surfaces related artifacts, from which claims are back-populated
- **Partial evidence**: Claims whose only supporting artifact was a duplicate (non-canonical) are still retrievable via the canonical artifact's evidence

### Example results (from `outputs/context_packs.json`)

**Q: "What is the current status of the California Power Deal?"**
- Current facts: `StatusChange | proj_cpd | Cancelled` (valid from 2001-10-05)
- Historical: Planning → On Hold chain preserved
- Evidence: Email from Jeff Skilling, `CPD – cancellation decision`, 2001-10-05

**Q: "What is the current budget for Wind Farm Alpha?"**
- Current: `BudgetChange | proj_wfa | $95M` (valid from 2001-09-26)
- Historical: $85M (initial) → $95M (revision approved by Skilling)
- Evidence: Multiple emails including the final `WFA budget approved – $95M`

---

## 7. Visualization

`visualization/index.html` — Standalone D3.js v7 force-directed graph.

**Features**:
- Node color by entity type (Person / Project / Org / Artifact / Claim)
- Claim nodes colored by validity (green = current, amber = historical)
- Dashed edges for `SUPERSEDED_BY` and `SUPPORTED_BY`
- Sidebar entity list with click-to-focus
- Type filter checkboxes (show/hide node categories)
- Validity filter (All / Current / Historical claims)
- Timeline slider to replay corpus chronologically
- Click any node → detail panel:
  - **Entity**: aliases, active dates, merged-from provenance, all claims (current + historical)
  - **Claim**: claim type, value, validity window, grounded evidence cards with excerpt
  - **Artifact**: sender, date, body excerpt, thread id
- Neighbor highlighting on node selection
- Zoom / pan / reset controls

**To run**: Open `visualization/index.html` from the `outputs/` directory (so the fetch to `../outputs/memory_graph.json` resolves) or use `python -m http.server` from the project root.

---

## 8. Adapting to Layer10's Production Environment

### Ontology changes

The schema adds three entity types for the full Layer10 environment:

| New Type | Source | Notes |
|----------|--------|-------|
| `SlackChannel` | Slack export | Messages become Artifacts with `source_type=slack` |
| `Ticket` | Jira/Linear | Issues become Artifacts; status transitions extracted from changelog |
| `Document` | Google Drive/Notion | Versioned documents with edit history |

New claim types needed:
- `MentionedTicket` (Slack message ↔ Jira issue)
- `BlockedBy` / `DependsOn` (Jira dependency graph)
- `CommentedOn` (person → ticket/doc)
- `ApprovedIn` (decision ↔ document or meeting)

### Unstructured + structured fusion

The key challenge is connecting a Slack discussion to the Jira ticket it produced (or vice versa). The pipeline handles this via:
1. **URL extraction**: Slack messages containing `jira.company.com/browse/ENG-123` → `MentionedTicket` claim
2. **Entity co-occurrence**: When the same `Person` entity appears in both a Slack thread and a Jira ticket within a time window, `CO_OCCURS_IN` edges are created
3. **Decision bridging**: A `DecidedTo` claim extracted from Slack can be linked to the Jira ticket that implements the decision if both share the same `Project` entity

### Long-term memory vs. ephemeral context

| Durable memory | Ephemeral context |
|---------------|------------------|
| `StatusChange`, `BudgetChange`, `Owns`, `DecidedTo`, `ReportsTo` | `ParticipatedIn`, day-to-day `WorksOn` signals |
| Claims with confidence ≥ 0.85 and ≥2 evidence sources | Single-source low-confidence claims |
| Claims stable for ≥14 days without contradiction | Claims from very recent ingestion (< 24h) |
| Entity records from HR system | Inferred aliases awaiting confirmation |

Decay mechanism: claims that are not re-evidenced within a configurable TTL have their confidence multiplied by a decay factor. When confidence drops below 0.4, the claim is demoted to `validity=historical`.

### Grounding and safety

- Every answer from the retrieval layer includes `source_id` + `excerpt` + `timestamp` — never a bare assertion
- Redaction: setting `artifact.is_canonical = False` cascades to retract all claims whose only support comes from that artifact. The cascade runs as a graph traversal over `SUPPORTED_BY` edges.
- Citation format in LLM-generated answers: every sentence maps back to at minimum one `source_id`
- Hallucination prevention: the retrieval layer only returns claims that exist in the graph; the LLM is instructed to cite its source_ids in the response, and the host verifies each citation against the evidence store

### Permissions

At ingestion time, each artifact is tagged with the ACL from its source system (Gmail labels, Slack channel visibility, Jira project permissions). The `access_filter` function described in §5 is applied at query time, not ingestion time, so ACL changes propagate immediately without re-indexing.

Key edge cases:
- User A can see the claim but not the supporting artifact → they see the claim with a "source restricted" annotation
- Artifact is deleted by user → `validity=retracted` on dependent claims; other users who had access to that artifact still see it flagged as retracted with the deletion timestamp

### Operational reality

| Concern | Approach |
|---------|---------|
| **Scale** | Artifact dedup uses MinHash (O(n) after band bucketing); entity index is an in-memory hash. For 10M artifacts: switch to ANN (FAISS/ScaNN) for embedding-based dedup |
| **Cost** | LLM extraction is triggered only for artifacts with body > 300 chars and where rule-based extraction yields < 2 claims. Typical ratio: 20% of artifacts hit LLM. |
| **Incremental updates** | Pipeline processes only new/modified artifacts (delta by `ingested_at`). Full re-extraction is triggered only on schema version bump. |
| **Evaluation** | Maintain a golden test set of 50 emails with hand-labeled entities and claims. Run on every pipeline code change. Track precision/recall per claim type. |
| **Regression testing** | Snapshot `memory_graph.json` + a set of reference questions with expected `current_facts`. CI fails if any reference answer changes unexpectedly. |

---

## Tradeoffs and Limitations

1. **Rule-based extraction is brittle for novel language**: The seed dictionaries require manual bootstrapping. In production, the LLM bootstraps new entities that can be promoted to seeds after human review.

2. **Jaccard shingle dedup misses semantic duplicates**: Two messages that say the same thing in different words won't be caught. In production, add an embedding-based similarity pass (sentence-transformers) for cross-message claim dedup.

3. **No coreference resolution across messages**: "He approved the budget" → we don't resolve "He" to "Jeff Skilling" without a coreference pass. The LLM extractor handles this within a single message; cross-message coreference would require a reading order pass over each thread.

4. **SQLite won't scale beyond ~10M messages**: Replace with PostgreSQL + `pgvector` for embedding similarity + `pg_trgm` for full-text search.

5. **The MergeLog is append-only**: Undo is a re-processing operation, not a single-row deletion. For production, wrap in a transaction log (event sourcing) so any merge can be rolled back atomically.
