"""
ingest.py – Corpus ingestion and normalization

Turns raw email JSON lines into Artifact objects with:
- Stable content-addressed IDs
- Normalized sender/recipient addresses
- Forward/quote stripping
- Thread grouping

Supports: email JSONL (this corpus), with extension points for
Slack JSON export, Jira REST API, and Gmail API.
"""

import json
import re
import hashlib
from typing import List, Dict, Iterator
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent))
from schema import Artifact, SCHEMA_VERSION


# ─────────────────────────────────────────────────────────────────
# Normalization helpers
# ─────────────────────────────────────────────────────────────────

_FORWARD_PATTERNS = [
    re.compile(r'-{3,}\s*Forwarded message\s*-{3,}', re.I),
    re.compile(r'-{3,}\s*Original Message\s*-{3,}', re.I),
    re.compile(r'^>{1,}.*$', re.M),           # quoted lines
    re.compile(r'^On .+ wrote:$', re.M),       # "On <date> X wrote:"
]

_SIGNATURE_PATTERNS = [
    re.compile(r'\n[-_]{2,}\n.*$', re.S),     # -- signature block
]

def strip_quoted_content(body: str) -> tuple[str, str]:
    """
    Returns (clean_body, quoted_portion).
    Removes forwarded content and > quote lines so extraction
    focuses on new content only. The quoted portion is preserved
    for forward/reply chain analysis.
    """
    # Find earliest forward marker
    earliest = len(body)
    for pat in _FORWARD_PATTERNS:
        m = pat.search(body)
        if m and m.start() < earliest:
            earliest = m.start()

    clean = body[:earliest].strip()
    quoted = body[earliest:].strip()

    # Strip signature from clean portion
    for pat in _SIGNATURE_PATTERNS:
        clean = pat.sub("", clean).strip()

    return clean, quoted


def normalize_email_address(addr: str) -> str:
    """Lowercase, strip display names, normalize known alias domains."""
    addr = addr.strip().lower()
    # strip "Display Name <addr>" format
    m = re.search(r'<([^>]+)>', addr)
    if m:
        addr = m.group(1)
    return addr


def content_hash(sender: str, subject: str, date: str) -> str:
    """Stable artifact id based on key identifying fields."""
    key = f"{normalize_email_address(sender)}|{subject.strip().lower()}|{date}"
    return "art_" + hashlib.sha256(key.encode()).hexdigest()[:14]


# ─────────────────────────────────────────────────────────────────
# Email JSONL reader
# ─────────────────────────────────────────────────────────────────

def iter_email_jsonl(path: str) -> Iterator[Dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def email_to_artifact(raw: Dict) -> Artifact:
    """Convert a raw email dict to a normalized Artifact."""
    sender = normalize_email_address(raw.get("from", ""))
    recipients = [normalize_email_address(r) for r in raw.get("to", [])]
    recipients += [normalize_email_address(r) for r in raw.get("cc", [])]
    recipients = list(dict.fromkeys(recipients))  # deduplicate, preserve order

    subject = raw.get("subject", "").strip()
    date = raw.get("date", "")
    body_raw = raw.get("body", "")
    clean_body, _quoted = strip_quoted_content(body_raw)

    art_id = raw.get("message_id") or content_hash(sender, subject, date)

    return Artifact(
        artifact_id=art_id,
        source_type="email",
        subject=subject,
        sender=sender,
        recipients=recipients,
        body=clean_body,
        timestamp=date,
        thread_id=raw.get("thread_id"),
        folder=raw.get("folder"),
        raw=raw,
        is_canonical=True,
    )


def ingest_corpus(corpus_path: str) -> List[Artifact]:
    """
    Main entry point. Reads a JSONL corpus and returns normalized Artifacts.

    For the real Enron dataset (directory of mbox/text files), implement
    `ingest_enron_maildir()` which walks the maildir tree and calls
    `email_to_artifact()` for each parsed email.Message object.
    """
    artifacts: List[Artifact] = []
    for raw in iter_email_jsonl(corpus_path):
        art = email_to_artifact(raw)
        artifacts.append(art)

    # Sort chronologically
    artifacts.sort(key=lambda a: a.timestamp)
    print(f"[ingest] Loaded {len(artifacts)} artifacts from {corpus_path}")
    return artifacts


# ─────────────────────────────────────────────────────────────────
# Extension stubs for Layer10 production sources
# ─────────────────────────────────────────────────────────────────

def ingest_slack_export(export_path: str) -> List[Artifact]:
    """
    Stub: parse Slack export JSON (channels/{channel}/YYYY-MM-DD.json).
    Maps: ts→timestamp, user→sender, text→body, thread_ts→thread_id.
    """
    raise NotImplementedError("Slack ingestion: implement per export schema")


def ingest_jira_rest(base_url: str, token: str, project_key: str) -> List[Artifact]:
    """
    Stub: call JIRA REST /rest/api/3/search with JQL, paginate,
    map issue fields to Artifact, map comments to child Artifacts.
    """
    raise NotImplementedError("JIRA ingestion: implement with requests + pagination")


def ingest_gmail_api(credentials_path: str, label: str = "INBOX") -> List[Artifact]:
    """
    Stub: use google-api-python-client to list/get messages,
    decode base64 body parts, normalize same as email_to_artifact().
    """
    raise NotImplementedError("Gmail ingestion: implement with google-auth")
