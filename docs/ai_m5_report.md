# TechBridge-AI — AI-M5 Report: Live Calibration & Real-Data Evaluation

> **Pilot Readiness Verdict**: **NOT READY FOR PRODUCTION / CONTROLLED PILOT (`NOT_READY_REQUIRES_REAL_CALIBRATION`)**
> Because no human-labeled TechBridge dataset or approved live-API evaluation run exists in the repository, all metrics observed below come from the **seeded synthetic fallback bundle (`seed=42`, `synthetic_mock_fixture`)** and offline mock providers. Per AI-M5 integrity rules, threshold calibration (`calibrated=False`) and pilot readiness (`ready_for_controlled_pilot=False`) remain explicitly blocked until real anonymized learner/instructor data is supplied.

---

## 1. Implemented Evaluation & Calibration Framework

- **Dataset Schemas & PII Anonymization Gate** ([app/schemas/evaluation_schema.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/schemas/evaluation_schema.py)):
  - Typed Pydantic schemas (`RagEvalRecord`, `ExamEvalRecord`, `CodeReviewEvalRecord`, `ChatbotEvalRecord`, `PerformanceEvalRecord`, `CalibrationDatasetBundle`) with mandatory `DataProvenance` (`human_labeled_real` vs `synthetic_mock_fixture`).
  - `find_pii_violations` / `validate_anonymization` / `load_and_validate_dataset` block datasets containing unredacted emails, phone numbers, or API secrets.
- **Calibration & Agreement Metrics** ([app/evaluation/calibration_metrics.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/calibration_metrics.py)):
  - Reuses `compute_qwk` and `compute_weighted_f1` from [benchmark_runner.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/benchmark_runner.py) and adds `compute_mae`, `compute_rmse`, `compute_pearson_r`, `compute_adjacent_agreement`, `calibrate_exam_score_bands` (`min_samples=30`), `calibrate_retrieval_distances` (Youden's J, `min_per_class=20`), and `compute_threshold_stability` (`±1pt` sensitivity check).
- **LLM Provider Comparison Harness** ([app/evaluation/provider_comparison.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/provider_comparison.py)):
  - Evaluates latency (`avg`, `p95`), JSON validity, quality match, token usage (`provider_metadata` or `estimated_chars_div_4`), and explicit configured cost (`ProviderPricing`). Enforces `allow_live_calls=False` by default, skipping registered remote providers without network calls.
- **Unified AI-M5 Runner & Readiness Gate** ([app/evaluation/m5_calibration_runner.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/m5_calibration_runner.py)):
  - Runs all 6 scope areas against `--dataset <real_anonymized.json>` or the deterministic seeded synthetic bundle (`--seed 42`) and outputs `pilot_readiness`.

---

## 2. Observed Metrics (Synthetic Fallback Bundle, `seed=42`)

| Component | Sample Size & Provenance | Observed Synthetic/Offline Metrics | Calibration Status |
|---|---|---|---|
| **RAG** | `5` corpus docs, `8` queries (`synthetic_mock_fixture`, coarse concept-projection embeddings) | `Recall@3 = 1.0`, `Recall@5 = 1.0`, `MRR@5 = 0.9375`, `relevant_mean_dist = 0.0145`, `irrelevant_mean_dist = 0.5342` | **Uncalibrated** (`insufficient_real_data`; needs `>=20` real pairs/class with `gemini-embedding-001`) |
| **Answer Assessment (ASAG)** | `13` cases (`synthetic_mock_fixture`, mocked aligned LLM outputs) | `MAE = 0.0`, `RMSE = 0.0`, `Pearson r = 1.0`, `QWK = 1.0`, `Weighted F1 = 1.0`, `exact_label_agreement = 1.0`, `adjacent (±10pt) = 1.0`, `human_review_rate = 0.1538` | **Uncalibrated** (`insufficient_real_data`; needs `>=30` human-scored items) |
| **Code Review** | `12` Python cases (`synthetic_mock_fixture`, zero code execution) | `syntax_detection_accuracy = 1.0`, `precision = 1.0`, `recall = 1.0`, `F1 = 1.0`, `false_positive_rate = 0.0`, `severity_agreement = 1.0` | **Deterministic rules verified**; real student bug recall unmeasured |
| **Chatbot** | `12` cases (`9` EN, `2` AR, `1` mixed; mocked RAG/LLM) | `factual_correctness = 1.0`, `citation_grounding_rate = 1.0`, `correct_abstention = 1.0`, `false_abstention = 0.0`, `unsupported_claim_rate = 0.0`, `bilingual_pass_rate = {en: 1.0, ar: 1.0, mixed: 1.0}` | **Uncalibrated** (`0.40` distance cutoff provisional) |
| **Performance Analytics** | `4` anonymized cases (`synthetic_mock_fixture`) | `average_score_mae = 0.0`, `band_accuracy = 1.0`, `progress_accuracy = 1.0`, `threshold_stability (±1pt) = 1.0` | Deterministic; cohort sensitivity unmeasured |
| **LLM Providers** | `2` offline mock profiles (`4` prompts each); `4` registered providers skipped (`allow_live_calls=False`) | `mock_strict_profile`: `json_validity=1.0`, `quality=1.0`, `avg_ms=0.006`; `mock_noisy_profile`: `json_validity=0.6667`, `quality=0.5`, `avg_ms=0.003` | Live Gemini/OpenAI/Groq/Ollama unexecuted (`skipped_offline_policy`) |

---

## 3. Calibration Recommendations & Provisional Thresholds
1. **RAG Retrieval Distances**: Keep `strong_semantic_only_max_distance = 0.40` and `max_relevant_cosine_distance = 0.85` marked **PROVISIONAL**. Once `>= 20` real relevant and `>= 20` real irrelevant `(query, chunk)` pairs are embedded with `gemini-embedding-001`, run `m5_calibration_runner --dataset <path>` to compute the empirical Youden's J cutoff.
2. **Exam Score Bands**: Keep provisional `(35, 85)` cutoffs (`<35` Incorrect, `35–84` Partially Correct, `>=85` Correct) until `>= 30` instructor-scored bilingual answers confirm or adjust cutoffs via `calibrate_exam_score_bands`.
3. **Performance Bands**: Keep deterministic `(90, 75, 60)` and `±2.0` progress tolerance; monitor borderline flip rate on real cohort grade distributions before adjusting.
4. **Live Provider Selection**: Before pilot launch, obtain explicit approval to execute `compare_llm_providers(allow_live_calls=True)` over a fixed anonymized subset to record real Gemini/OpenAI/Groq latency, JSON failure rate, and token cost.

---

## 4. Blocking Gaps Before Controlled Pilot
1. Real anonymized human-labeled datasets (`source_type="human_labeled_real"`) do not yet exist for RAG (`>=20` queries), ASAG (`>=30` double-scored answers), Chatbot, Code Review, or Performance cohorts.
2. Live `gemini-embedding-001` cosine distance calibration and live multi-provider LLM quality/cost benchmarking have not been run under explicit approval.
3. DOCX table extraction in `app/rag/document_loader.py` and non-Python AST support in `static_code_analyzer.py` remain open future enhancements.
