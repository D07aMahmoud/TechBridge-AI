# TechBridge AI — Literature Integrity Audit (Phase A)

> **Availability & Scope Notice**
> The full comparative AI literature survey document (abstract, taxonomy, master synthesis table, quantitative comparison claims, and numbered bibliography) was **not accessible** in this session's conversation context or in the repository (`docs/` was empty and `README.md` is 0 bytes).
> Per audit instructions, **no missing citations, metrics, or survey sections have been fabricated**. All internal-consistency checks (abstract study count vs. numbered bibliography, category counts vs. total studies, and master-table-vs-prose discrepancies) are marked **UNRESOLVED — BLOCKED ON SOURCE ARTIFACT**.
>
> Below is the primary-source verification of every specific study, model, and algorithmic reference explicitly named in the user instructions for this session.

---

## 1. Internal Consistency Audit Status

| Audit Check | Status | Notes |
|---|---|---|
| Abstract study count vs. numbered references | **UNRESOLVED** | Full survey abstract and numbered bibliography were not provided in workspace or session context. |
| Category counts vs. total studies | **UNRESOLVED** | Taxonomy breakdown not accessible in session context. |
| Master synthesis table vs. bibliography discrepancies | **UNRESOLVED** | Synthesis table not accessible in session context. |
| Overbroad superiority / unsuitability claims | **PARTIALLY AUDITED** | Where named in prompt (e.g., semantic chunking, BKT/DKT, custom fine-tuned LLMs), applicability constraints are evaluated against primary findings and TechBridge data reality below. |

---

## 2. Verified & Partially Verified Reference Matrix (Named Techniques/Studies)

### A. Retrieval-Augmented Generation (RAG)

| # | Cited Model / Paper | Exact Title, Authors, Venue, Year | Primary Identifier / URL | Audit Status | Primary-Source Scope, Datasets & Takeaways |
|---|---|---|---|---|---|
| 1 | **Qu et al. (2025)** — Semantic Chunking Cost Study | *Is Semantic Chunking Worth the Computational Cost?* — Renyi Qu, Ruixuan Tu, Forrest Sheng Bao. *Findings of NAACL 2025*, pp. 2155–2177 (2025). | ACL Anthology DOI: `10.18653/v1/2025.findings-naacl.114`; `arXiv:2410.13070` (`10.48550/arXiv.2410.13070`) | **VERIFIED** | Evaluated fixed-size, breakpoint-based semantic, and clustering-based semantic chunking across BEIR subsets (NFCorpus, NQ, HotpotQA, Scidocs, SciFact), synthetic stitched multi-topic docs, and RAGBench long docs (e.g., ConditionalQA, Qasper) using F1@5 and BERTScore (`gpt-4o-mini`). **Author conclusion:** semantic chunking adds high compute cost without consistent gains on natural documents; embedding backbone choice had larger impact than semantic chunking. |
| 2 | **BM25** — Probabilistic Lexical Retrieval | *The Probabilistic Relevance Framework: BM25 and Beyond* — Stephen E. Robertson, Hugo Zaragoza. *Foundations and Trends in Information Retrieval*, Vol. 3, No. 4, pp. 333–389 (2009). | DOI: `10.1561/1500000019` | **VERIFIED** | Formalizes Okapi BM25 term-frequency saturation and document-length normalization. Strong exact-match baseline for identifiers, technical terms (`INNER JOIN`, error codes), and exact keywords where dense embeddings can smooth over rare tokens. |
| 3 | **RRF** — Reciprocal Rank Fusion | *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* — Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher. *SIGIR '09*, pp. 758–759 (2009). | DOI: `10.1145/1571941.1572114` | **VERIFIED** | Unsupervised rank-based fusion: $\text{RRF}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$ (standard $k = 60$). Avoids fragile score-scale calibration between unnormalized lexical BM25 scores and dense cosine distances. |
| 4 | **M3-Embedding (BGE-M3)** | *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation* — Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, Zheng Liu. *Findings of ACL 2024* (2024). | `arXiv:2402.03216` (ACL Anthology Findings 2024) | **VERIFIED** | XLM-RoBERTa-large backbone supporting dense, sparse lexical, and multi-vector retrieval up to 8,192 tokens; benchmarked on MIRACL, MKQA, and MLDR. **Operational note:** Requires local GPU/RAM or external hosting to self-host and would force a full 3072-d → 1024-d ChromaDB vector migration away from `gemini-embedding-001`. |

### B. Automated Short Answer Grading (ASAG / Answer Assessment)

| # | Cited Model / Paper | Exact Title, Authors, Venue, Year | Primary Identifier / URL | Audit Status | Primary-Source Scope, Datasets & Takeaways |
|---|---|---|---|---|---|
| 5 | **Dependency Graph Alignment (Mohler et al., 2011)** | *Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments* — Michael Mohler, Razvan Bunescu, Rada Mihalcea. *ACL 2011* (2011). | ACL Anthology (`aclanthology.org`, ACL 2011) | **VERIFIED** *(ACL DOI string not separately fetched)* | Combines dependency-graph alignment with WordNet/corpus semantic similarity features fed to supervised ML on the Mohler CS ASAG dataset. Requires reference answers, dependency parsing, and labeled training pairs per question/domain. |
| 6 | **BERT + BiLSTM / Capsule ASAG** | Attributed in literature to BERT + BiLSTM + Capsule Network ASAG architectures (e.g., *Automatic Short-Answer Grading via BERT-Based Deep Neural Networks*) evaluated on Mohler and SciEntsBank. | Exact paper author/venue/DOI from supplied survey not accessible in session | **PARTIALLY VERIFIED** *(architecture & benchmarks confirmed; exact bibliography entry UNRESOLVED)* | Supervised neural ASAG trained on small labeled English datasets (Mohler CS, SciEntsBank). High accuracy on in-domain benchmark splits does **not** transfer zero-shot to bilingual Arabic/English open-ended technical exams without TechBridge labeled training data. |
| 7 | **Generic ASAG / ML Baselines** (`GPT-4 / Gemini baselines`, `BERT-based ASAG`, `LSTM / CNN scoring`, `SVR / Random Forest / GBDT`) | No specific primary citations supplied in prompt text | — | **UNRESOLVED — NO SPECIFIC CITATION SUPPLIED** | Classical ML (`SVR`/`RF`/`GBDT`) and neural (`BERT`/`LSTM`/`CNN`) ASAG require labeled `(question, reference_answer, student_answer, human_score)` corpora and typically evaluate via QWK, Pearson $r$, and RMSE. Cannot be trained until TechBridge collects human-scored responses. |

### C. Automated Code Review

| # | Cited Model / Paper | Exact Title, Authors, Venue, Year | Primary Identifier / URL | Audit Status | Primary-Source Scope, Datasets & Takeaways |
|---|---|---|---|---|---|
| 8 | **LLaMA-Reviewer** | *LLaMA-Reviewer: Advancing Code Review Automation with Large Language Models through Parameter-Efficient Fine-Tuning* — Junyi Lu, Lei Yu, Xiaojia Li, Li Yang, Chun Zuo. *34th IEEE ISSRE 2023* (2023). | `arXiv:2308.11148`; DOI: `10.48550/arXiv.2308.11148` | **VERIFIED** *(primary numerical table values not transcribed without reading full PDF)* | Parameter-efficient fine-tuning (LoRA, prefix-tuning) of LLaMA-6.7B evaluated on the CodeReviewer dataset (GitHub PR diffs & review comments) using metrics such as BLEU / exact match. Targets industrial PR diffs, not multi-language educational student exercises without labeled educational diff corpora. |
| 9 | **Carllm** | *Fine-Tuning Large Language Models to Improve Accuracy and Comprehensibility of Automated Code Review* — Yongda Yu, Guoping Rong, Haifeng Shen, He Zhang, Dong Shao, Min Wang, Zhao Wei, Yong Xu, Juhong Wang. *ACM Transactions on Software Engineering and Methodology (TOSEM)* (published online 2024; print 2025). | Author/university & GitHub replication package (`1,793` GitHub projects); ACM DOI unconfirmed in snippet | **PARTIALLY VERIFIED** | Evaluates LoRA fine-tuned open-source LLMs (LLaMA/Magicoder) on binary issue detection (Accuracy, Precision, Recall, F1) and review comprehensibility (localization, explanation, repair utility). Requires GPU training & curated diff labels; not directly drop-in for TechBridge's multi-language single-snippet student review service. |
| 10 | **CodeBERT** | *CodeBERT: A Pre-Trained Model for Programming and Natural Languages* — Zhangyin Feng, Daya Guo, Duyu Tang, Nan Duan, Xiaocheng Feng, Ming Gong, Linjun Shou, Bing Qin, Ting Liu, Daxin Jiang, Ming Zhou. *Findings of EMNLP 2020*, pp. 1536–1547 (2020). | DOI: `10.18653/v1/2020.findings-emnlp.139`; `arXiv:2002.08155` | **VERIFIED** | Bimodal encoder pretrained on 6 languages (Python, Java, JS, PHP, Ruby, Go) via MLM + replaced token detection. Encoder-only; cannot generate natural-language educational feedback without an added decoder or fine-tuned downstream head. |
| 11 | **CodeT5** | *CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation* — Yue Wang, Weishi Wang, Shafiq Joty, Steven C. H. Hoi. *EMNLP 2021* (2021). | `arXiv:2109.00859` (`10.48550/arXiv.2109.00859`) | **VERIFIED** | Identifier-aware encoder-decoder pretrained on CodeSearchNet (+ C/C#). Requires task-specific fine-tuning and GPU serving to rival API-backed modern LLMs on open-ended pedagogical explanations. |

### D. Learner Performance Analysis

| # | Cited Model / Paper | Exact Title, Authors, Venue, Year | Primary Identifier / URL | Audit Status | Primary-Source Scope, Datasets & Takeaways |
|---|---|---|---|---|---|
| 12 | **BKT** — Bayesian Knowledge Tracing | *Knowledge tracing: Modeling the acquisition of procedural knowledge* — Albert T. Corbett, John R. Anderson. *User Modeling and User-Adapted Interaction*, Vol. 4, No. 4, pp. 253–278 (1994). | DOI: `10.1007/BF01099821` | **VERIFIED** | 2-state HMM per knowledge component ($P(L_0)$, $P(T)$, $P(G)$, $P(S)$). **Data prerequisite:** ordered, skill-tagged longitudinal binary/item attempt sequences per learner—not aggregate snapshot averages. |
| 13 | **DKT** — Deep Knowledge Tracing | *Deep Knowledge Tracing* — Chris Piech, Jonathan Bassen, Jonathan Huang, Surya Ganguli, Mehran Sahami, Leonidas J. Guibas, Jascha Sohl-Dickstein. *NeurIPS 2015* (2015). | `arXiv:1506.05908` | **VERIFIED** | RNN/LSTM sequence model predicting next-interaction correctness across skill-tagged interaction logs (e.g., ASSISTments, Khan Academy). **Data prerequisite:** thousands of sequential timestamped learner-item interactions; unusable on single-snapshot `PerformanceAnalysisInput` payloads. |
| 14 | **Explainable ML / RF / GBDT** | No specific primary citations supplied in prompt text | — | **UNRESOLVED — NO SPECIFIC CITATION SUPPLIED** | Tabular risk/grade models require labeled historical student cohorts; deterministic rule/metric computation must precede any ML or LLM narrative layer. |

---

## 3. Summary of Key Methodological Corrections & Disclaimers

1. **No universal chunking winner**: Qu et al. (2025) specifically refute the common survey claim that semantic chunking universally outperforms simpler chunking; on natural documents, fixed/structure-aware baselines match or beat semantic chunking at a fraction of the compute cost.
2. **Benchmark scores do not imply TechBridge readiness**: High scores on Mohler/SciEntsBank (English short answers), CodeReviewer/GitHub PR diffs, or ASSISTments (longitudinal clickstream logs) do not justify training or deploying custom neural models in TechBridge before matching labeled datasets exist.
3. **Resolving blocked audit items**: Once the full comparative survey markdown/PDF and numbered bibliography are added under `docs/`, Section 1 and the three `PARTIALLY VERIFIED` / `UNRESOLVED` rows above can be completed verbatim without assumptions.
