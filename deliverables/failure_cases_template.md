# Failure-Case Analysis

This supporting analysis uses the saved `evaluation_per_case.csv` results. The main submission report already includes this analysis, so this file is optional in the submission bundle.

In the evaluation output, rank `0` means the expected source was not found in the top five. Ranks `1`–`5` indicate the expected source's position in those results. The possible causes and next steps below are hypotheses, not experimentally verified fixes.

## Retrieval cases

### T01 — Warehouse architecture (text)

- **Question:** What does Snowflake's multi-cluster warehouse architecture separate?
- **Expected source:** `056_warehouses-overview.pdf`
- **Observed:** Expected source was absent from the top five (`rank=0`). All five retrieved chunks were image chunks from other Snowflake/Azure presentations. Answer-context keyword coverage was `0.1667`.
- **Possible explanation / next step:** The word “architecture” may have routed the text query toward image chunks. Test text-only or multi-modality retrieval and compare the results.

### TAB02 — Credit consumption units (table)

- **Question:** What units are used in the credit consumption table?
- **Expected source:** `024_CreditConsumptionTable.pdf`
- **Observed:** Expected source was retrieved at rank 5, on page 25. This is a hit, but it was weakly ranked. Answer-context keyword coverage was `0.2222`.
- **Possible explanation / next step:** The relevant table may not rank highly against broader FinOps tables. Try improving table summaries or table-aware reranking, then rerun the evaluation.

### TAB10 — Data-sharing comparison (table)

- **Question:** What is a typical dimension in a data-sharing comparison table?
- **Expected source:** `052_229664374.pdf`
- **Observed:** Expected source was absent from the top five (`rank=0`). The results were tables from semantic-layer and security documents. Answer-context keyword coverage was `0.3636`.
- **Possible explanation / next step:** The query's data-sharing terminology may not align with the indexed table text. Try expanding table summaries or query terms for data sharing, then rerun the evaluation.

### IMG01 — Data-platform architecture diagram (image)

- **Question:** What components are shown in a Snowflake data platform architecture diagram?
- **Expected source:** `009_7-snowflake-reference-architectures-application-builders.pdf`
- **Observed:** Expected source was absent from the top five (`rank=0`). Other image chunks were returned. Answer-context keyword coverage was `0.3077`.
- **Possible explanation / next step:** OCR may capture words without capturing diagram relationships or enough source-specific context. Reviewed image descriptions or image captions could be tested in a later run.

## Scope and limitation

These are retrieval observations, not proof that generated answers were wrong. Answer-context coverage is keyword overlap; it does not measure whether an answer is supported by its cited source. No answer-grounding failure is claimed here because generated answers and their cited passages have not been manually checked.
