# Multimodal Document Retrieval - Part A

This repository contains the implementation and reproducibility materials for PCAM ZG516 Assignment 2 Part A. It builds a local retrieval-augmented question-answering prototype over public Snowflake and Azure data-platform documents.

## Submission overview

The current evaluation artifacts describe a 101-document corpus and a 30-question golden set with 10 text, 10 table, and 10 image questions. The saved retrieval evaluation reports:

| Metric | Current result | Interpretation |
|---|---:|---|
| Recall@5 | 0.3000 | The exact expected source appears in the top five for 9 of 30 questions. |
| MRR | 0.2067 | Reciprocal rank of the expected source; misses count as zero. |
| Answer-context coverage | 0.3724 | Keyword overlap of expected-answer terms with retrieved context; not a factuality score. |
| Retrieval P50 / P95 | 0.0162 s / 0.0286 s | Chroma query time; excludes query embedding and answer generation. |
| Top-k retrieval consistency | 1.0000 | Repeated retrieval returned the same top-k list; this is not generated-answer consistency. |
| Estimated token reduction | 82.44% | Optimized top-k context compared with the estimated full-document baseline. |

These are the values in `deliverables/evaluation_summary.json`; rerunning evaluation will replace them. They should be reported with their limitations. In particular, exact-source retrieval is weak for tables and images, and retrieval latency is not end-to-end question-answering latency.

The latest recorded full-corpus ingestion used RapidOCR and produced 478 image chunks with usable OCR text from 101 processed files. OCR makes recognized text searchable; it does not provide complete visual or diagram understanding. The current prompt-ablation output covers all 30 questions for each of five prompt variants. Its keyword-overlap measures are proxies, not expert correctness scores. See `deliverables/prompt_ablation.csv`, `deliverables/auto_eval_agreement.json`, and `deliverables/self_improvement_log.csv` for details.

Before submitting, ensure the final report uses the same current artifacts and metrics, member contribution/lesson fields are complete, and any required presentation/demo and corpus approval are included. The report contains the primary failure analysis; `deliverables/failure_cases_template.md` is optional supporting detail and does not establish answer grounding. Generated-answer consistency across five repeated runs is not established by the top-k retrieval consistency metric.

## Reproduce from a clean environment

Run commands from the repository root. The source documents must be available under `corpus/`.

### 1. Set up Python

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Inventory the corpus

```powershell
python code\corpus_inventory.py
```

This writes `deliverables/corpus_inventory.csv` and `deliverables/corpus_inventory_summary.json`.

### 3. Ingest all supported documents with OCR enabled

The full-corpus OCR run may take a long time. Each ingestion run replaces the existing Chroma `pilot` collection. Do not run it if you need to preserve the current index.

Windows PowerShell:

```powershell
$env:PART_A_INGEST_ALL = "1"
Remove-Item Env:PART_A_SKIP_OCR -ErrorAction SilentlyContinue
python code\pilot_ingestion.py
```

Linux or macOS:

```bash
PART_A_INGEST_ALL=1 python code/pilot_ingestion.py
```

The script writes the Chroma index and ingestion artifacts under `corpus/pilot_out/`, including `ingest_log.csv`. Check the log for the OCR engine, `images_with_ocr_text`, and file errors. If OCR dependencies are unavailable, image-derived text may not be indexed.

To run a smaller pilot without OCR, leave `PART_A_INGEST_ALL` unset and set `PART_A_SKIP_OCR=1`. This is a smoke-test configuration, not the full multimodal ingestion used for the latest recorded results.

Optional image captioning can be enabled by setting a compatible Hugging Face image-captioning model before ingestion. This requires model download, additional disk space, and more processing time:

```powershell
$env:PART_A_IMAGE_CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
python code\pilot_ingestion.py
```

Captioning is optional and can change retrieval results; rerun the evaluations after changing the index.

### 4. Run the interactive demo

```powershell
# Retrieve and display passages only; does not load an answer-generating LLM
python code\demo_part_a.py --mode retrieval

# Retrieve passages and generate an answer
python code\demo_part_a.py --mode generate

# Show both retrieved passages and the generated answer
python code\demo_part_a.py --mode both --prompt-variant zero_shot
```

Enter a question at the prompt and type `exit` to quit. The first generation run downloads the default Qwen model from Hugging Face and requires internet access and disk space. CPU generation may be slow. Retrieval-only mode does not load the LLM. Available prompt variants are `zero_shot`, `f_string`, `three_shot`, `jinja2`, and `react_or_create`.

### 5. Run tests and evaluations

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run retrieval evaluation, including five-repeat top-k consistency:

```powershell
python code\part_a_evaluate.py --k 5 --repeat 5
```

Run prompt ablation across the complete 30-question golden set:

```powershell
python code\prompt_ablation.py --model Qwen/Qwen2.5-0.5B-Instruct
```

Run the reference-free automatic evaluation and local LLM judge after prompt ablation:

```powershell
python code\auto_evaluate.py --variant zero_shot --model Qwen/Qwen2.5-0.5B-Instruct
```

These generation evaluations can be lengthy on CPU. The automatic lexical metrics and small local LLM judge are imperfect proxies; inspect results and manually review generated answers and citations before making quality claims. Evaluation scripts overwrite their corresponding output files under `deliverables/`.

## Key submission and evidence files

- `code/`: ingestion, demo, retrieval, guardrails, and evaluation implementation.
- `tests/`: focused unit tests.
- `deliverables/golden_set.jsonl`: hand-curated evaluation questions and expected sources.
- `deliverables/corpus_inventory.csv` and `corpus_inventory_summary.json`: corpus inventory evidence.
- `deliverables/evaluation_summary.json`, `evaluation_per_case.csv`, and `e3_retrieval_comparison.csv`: retrieval metrics and per-case evidence.
- `deliverables/e2_chunking_comparison.csv` and `nfr2_token_comparison.csv`: chunking and token-efficiency experiments.
- `deliverables/prompt_ablation.csv` and `prompt_ablation_per_case.csv`: full prompt-variant comparison and per-question results.
- `deliverables/auto_eval_comparison.csv` and `auto_eval_agreement.json`: automatic evaluation and agreement evidence.
- `deliverables/self_improvement_log.csv` and `self_improvement_best_prompt.txt`: prompt-iteration evidence and selected prompt.
- `deliverables/guardrail_spec.md`, `guardrail_tests.csv`, and `fr4_guardrail_overhead.json`: guardrail design and recorded tests/timing.
- `deliverables/design.md` and `code/ontology.yaml`: design and metadata vocabulary.
- Submit the completed report, contribution statement, and required presentation/demo as separate assignment deliverables. `deliverables/report_template.md` is a template; the report contains the primary failure analysis, with `deliverables/failure_cases_template.md` available as optional supporting detail.
