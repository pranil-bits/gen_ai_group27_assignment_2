"""Experiment E2: Compare chunking and/or embedding configurations on the golden set.

Usage:
    python code/exp_e2_chunking.py
    python code/exp_e2_chunking.py --k 5 --models BAAI/bge-small-en-v1.5
"""

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from part_a_utils import chunk_text

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "corpus" / "pilot_out" / "pilot_chunks.jsonl"
GOLDEN_PATH = ROOT / "deliverables" / "golden_set.jsonl"
OUT_PATH = ROOT / "deliverables" / "e2_chunking_comparison.csv"

CHUNKING_CONFIGS = [
    ("small_150_30", 150, 30),
    ("default_250_40", 250, 40),
    ("large_500_80", 500, 80),
]


def load_golden():
    with open(GOLDEN_PATH, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_page_texts():
    """Reconstruct page-level text and preserve table/image chunks from pilot_chunks.jsonl."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"{CHUNKS_PATH} not found. Run 'python code/pilot_ingestion.py' first."
        )
    text_by_page = defaultdict(list)
    non_text = []
    with open(CHUNKS_PATH, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("modality") == "text":
                text_by_page[(row["doc_id"], row["page"])].append(row["text"])
            else:
                non_text.append({
                    "doc_id": row["doc_id"],
                    "page": row["page"],
                    "modality": row.get("modality", "table"),
                    "text": row["text"],
                })
    pages = [
        {"doc_id": doc_id, "page": page, "text": " ".join(parts)}
        for (doc_id, page), parts in sorted(text_by_page.items())
    ]
    return pages, non_text


def keyword_coverage(answer, context):
    expected = set(re.findall(r"[a-z0-9]+", answer.lower()))
    actual = set(re.findall(r"[a-z0-9]+", context.lower()))
    stop = {"a", "an", "the", "of", "and", "to", "for", "in", "is", "it", "with", "that", "or"}
    expected -= stop
    return len(expected & actual) / len(expected) if expected else 0.0


def build_records(pages, non_text, chunk_size, overlap):
    records = list(non_text)
    for page in pages:
        for chunk in chunk_text(page["text"], size=chunk_size, overlap=overlap):
            records.append({
                "doc_id": page["doc_id"],
                "page": page["page"],
                "modality": "text",
                "text": chunk,
            })
    return records


def evaluate_config(records, golden, model, model_name, config_name, chunk_size, overlap, k=5):
    t0 = time.perf_counter()
    texts = [r["text"] for r in records]
    doc_embs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    index_seconds = time.perf_counter() - t0

    prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name.lower() else ""
    q_embs = model.encode([prefix + g["question"] for g in golden], normalize_embeddings=True, show_progress_bar=False)
    sims = np.matmul(q_embs, doc_embs.T)

    hits = 0
    mrr_sum = 0.0
    cov_sum = 0.0
    ctx_tokens = []

    for i, row in enumerate(golden):
        top_idx = np.argsort(-sims[i])[:k]
        expected_stem = row["source"].replace(".pdf", "").replace(".pptx", "")
        rank = 0
        retrieved_texts = []
        for pos, idx in enumerate(top_idx, 1):
            rec = records[int(idx)]
            retrieved_texts.append(rec["text"])
            if rank == 0 and expected_stem in rec["doc_id"]:
                rank = pos
        if rank:
            hits += 1
            mrr_sum += 1.0 / rank
        context = "\n".join(retrieved_texts)
        cov_sum += keyword_coverage(row["answer"], context)
        ctx_tokens.append(int(round(len(context.split()) * 1.3)))

    n = len(golden)
    return {
        "config": config_name,
        "embedding_model": model_name,
        "chunk_words": chunk_size,
        "overlap_words": overlap,
        "total_chunks": len(records),
        "index_seconds": round(index_seconds, 2),
        "avg_context_tokens": round(sum(ctx_tokens) / n, 1),
        "recall_at_k": round(hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "answer_context_coverage": round(cov_sum / n, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="E2: Compare chunking and embedding configurations.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["BAAI/bge-small-en-v1.5"],
        help="One or more SentenceTransformer model names to compare.",
    )
    args = parser.parse_args()

    golden = load_golden()
    pages, non_text = load_page_texts()
    results = []

    for model_name in args.models:
        model = SentenceTransformer(model_name)
        for config_name, chunk_size, overlap in CHUNKING_CONFIGS:
            records = build_records(pages, non_text, chunk_size, overlap)
            row = evaluate_config(
                records, golden, model, model_name, config_name, chunk_size, overlap, k=args.k
            )
            results.append(row)
            print(row)

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved E2 comparison table to {OUT_PATH}")


if __name__ == "__main__":
    main()
