"""
pipeline.py – End-to-End Layer10 Memory Pipeline

Usage:
    python pipeline.py [--corpus corpus/sample_emails.jsonl] [--llm-key <key>]

Steps:
  1. Generate corpus (if not exists)
  2. Ingest → normalize Artifacts
  3. Extract → Entities + Claims
  4. Dedup → canonical Entities, versioned Claims, MergeLog
  5. Build memory graph + evidence store
  6. Run example retrievals
  7. Output: outputs/memory_graph.json, outputs/context_packs.json

All intermediate outputs are written to outputs/ for inspection.
"""

import sys
import json
import argparse
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "corpus"))

from ingest import ingest_corpus
from extract import run_extraction_pipeline
from dedup import run_dedup_pipeline
from graph_builder import build_memory_graph
from retrieval import run_example_retrievals


def main():
    parser = argparse.ArgumentParser(description="Layer10 Memory Pipeline")
    parser.add_argument("--corpus", default="corpus/sample_emails.jsonl",
                        help="Path to JSONL corpus")
    parser.add_argument("--llm-key", default=None,
                        help="Anthropic API key for LLM extraction (optional)")
    parser.add_argument("--output-dir", default="outputs",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = args.corpus

    # ── Step 0: Generate corpus if needed ────────────────────────
    if not Path(corpus_path).exists():
        print("Corpus not found — generating...")
        import subprocess, sys
        subprocess.run([sys.executable, "corpus/generate_corpus.py"], check=True)

    print("\n" + "="*60)
    print("LAYER10 MEMORY PIPELINE")
    print("="*60)

    # ── Step 1: Ingest ────────────────────────────────────────────
    print("\n[1/5] Ingesting corpus...")
    artifacts = ingest_corpus(corpus_path)

    # ── Step 2: Extract ───────────────────────────────────────────
    print("\n[2/5] Extracting entities and claims...")
    extraction_results = run_extraction_pipeline(
        artifacts,
        llm_api_key=args.llm_key,
    )

    # Save intermediate extraction output
    extraction_dump = []
    for r in extraction_results:
        extraction_dump.append({
            "artifact_id": r.artifact.artifact_id,
            "subject": r.artifact.subject,
            "claims_count": len(r.claims),
            "quality_flags": r.quality_flags,
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "claim_type": c.claim_type,
                    "subject_id": c.subject_id,
                    "object_id": c.object_id,
                    "confidence": c.confidence,
                    "evidence_count": len(c.evidence),
                }
                for c in r.claims
            ],
        })
    with open(output_dir / "extraction_results.json", "w") as f:
        json.dump(extraction_dump, f, indent=2)
    print(f"   → Extraction results saved to {output_dir}/extraction_results.json")

    # ── Step 3: Dedup ─────────────────────────────────────────────
    print("\n[3/5] Deduplication and canonicalization...")
    deduped_artifacts, canonical_entities, versioned_claims, merge_log = \
        run_dedup_pipeline(artifacts, extraction_results)

    with open(output_dir / "merge_log.json", "w") as f:
        json.dump(merge_log.to_list(), f, indent=2)
    print(f"   → Merge log saved to {output_dir}/merge_log.json "
          f"({len(merge_log.entries)} merges)")

    # ── Step 4: Build memory graph ────────────────────────────────
    print("\n[4/5] Building memory graph...")
    db_path = str(output_dir / "evidence.db")
    graph_path = str(output_dir / "memory_graph.json")

    graph, graph_data = build_memory_graph(
        deduped_artifacts,
        canonical_entities,
        versioned_claims,
        merge_log,
        db_path=db_path,
        output_path=graph_path,
    )

    # ── Step 5: Retrieval ─────────────────────────────────────────
    print("\n[5/5] Running example retrievals...")
    context_packs_path = str(output_dir / "context_packs.json")
    run_example_retrievals(
        graph_path=graph_path,
        db_path=db_path,
        output_path=context_packs_path,
    )

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"  Artifacts (total):      {len(artifacts)}")
    print(f"  Artifacts (canonical):  {sum(1 for a in deduped_artifacts if a.is_canonical)}")
    print(f"  Entities (canonical):   {len(canonical_entities)}")
    print(f"  Claims (total):         {len(versioned_claims)}")
    print(f"  Claims (current):       {sum(1 for c in versioned_claims if c.validity == 'current')}")
    print(f"  Claims (historical):    {sum(1 for c in versioned_claims if c.validity == 'historical')}")
    print(f"  Merge log entries:      {len(merge_log.entries)}")
    print(f"\nOutputs written to: {output_dir}/")
    print(f"  memory_graph.json      — full serialized graph")
    print(f"  evidence.db            — SQLite evidence store")
    print(f"  context_packs.json     — example retrieval results")
    print(f"  merge_log.json         — full dedup audit trail")
    print(f"  extraction_results.json — per-artifact extraction details")
    print(f"\nVisualization: open visualization/index.html in your browser")
    print("="*60)


if __name__ == "__main__":
    main()
