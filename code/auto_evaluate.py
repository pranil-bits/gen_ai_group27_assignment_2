"""Task A4 / E5: Alternative automatic evaluation without hand labels + golden-set agreement.

Implements two reference-free metrics (no golden answer used):
1. Reference-free lexical faithfulness (fraction of answer content terms supported by retrieved
   evidence + citation check).
2. Local open-weight LLM-as-judge rubric score (1-5) using Qwen/Qwen2.5-0.5B-Instruct.

Compares automatic scores against the golden-set keyword recall from prompt_ablation_per_case.csv.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from demo_part_a import DEFAULT_LLM_MODEL, generate_answer, load_llm, search
from part_a_utils import build_public_where, classify_modality, format_collection_error

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "deliverables" / "golden_set.jsonl"
ABLATION_CASES = ROOT / "deliverables" / "prompt_ablation_per_case.csv"
OUT_CSV = ROOT / "deliverables" / "auto_eval_comparison.csv"
OUT_JSON = ROOT / "deliverables" / "auto_eval_agreement.json"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "which", "with", "sources", "page",
}


def content_words(text):
    return {
        w for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) > 2 and w not in STOP_WORDS
    }


def reference_free_faithfulness(answer, evidence_text):
    """Score grounding purely against retrieved evidence (no golden answer needed)."""
    body = answer.split("Sources:")[0].strip()
    has_citation = bool(re.search(r"\[.+?,\s*page\s*\d+\]", answer))
    if not body or body.lower().startswith("insufficient evidence"):
        return 0.0, has_citation
    ans_words = content_words(body)
    ev_words = content_words(evidence_text)
    if not ans_words:
        return 0.0, has_citation
    overlap = len(ans_words & ev_words) / len(ans_words)
    return round(overlap, 4), has_citation


def llm_judge_score(question, answer, evidence_text, tokenizer, llm):
    """Reference-free 1-5 rubric judge using the local open-weight LLM."""
    prompt = (
        "Rate how well the Answer is supported by the Evidence for the Question.\n"
        "Rubric: 1=unsupported/wrong, 2=mostly unsupported, 3=partially supported, "
        "4=mostly supported and relevant, 5=fully supported, accurate, and cited.\n"
        f"Question: {question}\n"
        f"Evidence: {evidence_text[:1200]}\n"
        f"Answer: {answer[:600]}\n"
        "Respond with ONLY a single integer from 1 to 5."
    )
    raw = generate_answer(prompt, tokenizer, llm, max_new_tokens=16)
    match = re.search(r"[1-5]", raw)
    return int(match.group(0)) if match else 3


def pearson(xs, ys):
    if len(xs) < 2:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return round(num / den, 4) if den else 0.0


def main():
    parser = argparse.ArgumentParser(description="Reference-free automatic evaluation and golden-set agreement.")
    parser.add_argument("--variant", default="zero_shot", help="Prompt variant from prompt_ablation_per_case.csv.")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases (smoke test).")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Run only lexical reference-free faithfulness.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    golden_map = {}
    with open(GOLDEN_PATH, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                golden_map[row["id"]] = row

    with open(ABLATION_CASES, encoding="utf-8") as handle:
        ablation_rows = [r for r in csv.DictReader(handle) if r["prompt_variant"] == args.variant]
    if args.limit is not None:
        ablation_rows = ablation_rows[:args.limit]
    if not ablation_rows:
        raise ValueError(f"No rows found for variant '{args.variant}' in {ABLATION_CASES}")

    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    chroma_path = ROOT / "corpus" / "pilot_out" / "chroma"
    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        collection = client.get_collection("pilot")
    except Exception as exc:
        raise RuntimeError(format_collection_error("pilot", chroma_path)) from exc

    tokenizer = llm = None
    if not args.skip_llm_judge:
        tokenizer, llm = load_llm(args.model)

    rows_out = []
    for item in ablation_rows:
        qid = item["question_id"]
        g = golden_map[qid]
        modality = classify_modality(g["question"], default=g["modality"])
        where = build_public_where(modality if modality in ("table", "image") else None)
        res = search(g["question"], embed_model, collection, k=args.top_k, where=where)
        if not res["documents"][0]:
            res = search(g["question"], embed_model, collection, k=args.top_k, where=build_public_where())
        evidence_text = "\n".join(res["documents"][0])

        ref_free, has_cit = reference_free_faithfulness(item["answer"], evidence_text)
        judge = (
            llm_judge_score(g["question"], item["answer"], evidence_text, tokenizer, llm)
            if llm is not None else None
        )
        golden_recall = float(item["answer_keyword_recall"])
        auto_pass = ref_free >= 0.30 and has_cit
        golden_pass = golden_recall >= 0.30
        rows_out.append({
            "question_id": qid,
            "modality": g["modality"],
            "golden_answer_recall": round(golden_recall, 4),
            "auto_ref_free_faithfulness": ref_free,
            "has_citation": has_cit,
            "llm_judge_1_to_5": judge if judge is not None else "",
            "golden_pass": golden_pass,
            "auto_pass": auto_pass,
            "agree": golden_pass == auto_pass,
        })

    golden_scores = [r["golden_answer_recall"] for r in rows_out]
    auto_scores = [r["auto_ref_free_faithfulness"] for r in rows_out]
    agreement_rate = round(sum(r["agree"] for r in rows_out) / len(rows_out), 4)
    summary = {
        "variant": args.variant,
        "cases_evaluated": len(rows_out),
        "avg_golden_answer_recall": round(sum(golden_scores) / len(golden_scores), 4),
        "avg_auto_ref_free_faithfulness": round(sum(auto_scores) / len(auto_scores), 4),
        "citation_rate": round(sum(r["has_citation"] for r in rows_out) / len(rows_out), 4),
        "pearson_golden_vs_ref_free": pearson(golden_scores, auto_scores),
        "binary_pass_agreement_rate": agreement_rate,
        "disagreement_ids": [r["question_id"] for r in rows_out if not r["agree"]],
    }
    if llm is not None:
        judge_scores = [r["llm_judge_1_to_5"] for r in rows_out]
        summary["avg_llm_judge_1_to_5"] = round(sum(judge_scores) / len(judge_scores), 2)
        summary["pearson_golden_vs_llm_judge"] = pearson(golden_scores, judge_scores)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    with open(OUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
