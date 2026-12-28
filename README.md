# `llm-eval-harness` — Automated LLM, RAG & Agent Evaluation Platform with CI/CD Regression Gating

Production-grade automated evaluation harness (Python library + Typer/Rich CLI + FastAPI Tracking Service) designed to catch quality regressions, hallucinations, broken JSON contracts, and agent tool-calling failures **before** prompt, model, or retrieval changes ship to production.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Datasets["Golden Datasets & Stress Testing"]
        D1["YAML / JSONL Loader<br/>(SHA-256 Fingerprinting)"]
        D2["Adversarial Perturber<br/>(Injection, Typos, Distractors)"]
        D1 --> D2
    end

    subgraph Runner["Async Evaluation Engine"]
        T["Target Adapters<br/>HTTP / OpenAI / Callable / Simulated"]
        E["EvalRunner<br/>asyncio.Semaphore + Tenacity Retries<br/>p50/p95/p99 Latency & USD Cost"]
        DB[("SQLite Run Store")]
        T <--> E
        E --> DB
    end

    subgraph Evaluators["Modular Evaluator Registry"]
        DET["Deterministic<br/>ExactMatch · TokenF1 · JSONSchema<br/>Constraints · ToolTrajectory"]
        RAG["RAGAS-Inspired RAG<br/>Faithfulness · ContextRecall<br/>ContextPrecision · AnswerRelevancy"]
        JDG["LLM-as-a-Judge<br/>Rubric 1–5 + Position-Bias<br/>Mitigated Pairwise A/B"]
    end

    subgraph Decision["Statistical Comparison & CI/CD Gate"]
        STAT["StatisticalComparator<br/>Bootstrap 95% CI + Paired<br/>Permutation & Welch Tests"]
        GATE["RegressionGate<br/>YAML Policy (PASS / FAIL)<br/>Exit Code 0 / 1"]
        REP["Jinja2 Reporter<br/>GitHub PR Markdown & HTML"]
        STAT --> GATE --> REP
    end

    Datasets --> E
    E <--> Evaluators
    DB --> STAT
```

---

## Key Capabilities

### 1. Golden Dataset Management & Adversarial Stress Testing (`src/llm_eval/datasets/`)
- **Strict Pydantic v2 Schemas**: `EvalCase`, `EvalDataset`, `RAGContext`, `ToolCallExpectation`, `ConstraintSpec`, `EvalRunResult`, `CaseScore`, `ComparisonReport`, `GatePolicy`, `GateVerdict`.
- **Deterministic Dataset Versioning**: Every loaded dataset receives a canonical **SHA-256 fingerprint** so CI gates verify baseline and candidate runs were measured on the exact same test set.
- **Built-in Golden Benchmarks** (36 realistic cases across 3 suites):
  - [`datasets/rag_qa_golden.yaml`](datasets/rag_qa_golden.yaml) — 12 enterprise cloud/security/SRE RAG QA cases (including abstention & distractor chunks).
  - [`datasets/agent_tools_golden.yaml`](datasets/agent_tools_golden.yaml) — 12 multi-step agent tool-calling workflows (support, SRE, finance, DevSecOps).
  - [`datasets/structured_extraction_golden.yaml`](datasets/structured_extraction_golden.yaml) — 12 strict Draft-7 JSON Schema extraction cases (nested objects, enums, date regexes).
- **Adversarial Perturbation Generator (`perturbation.py`)**: Synthesizes `prompt_injection`, `typo_noise`, and `distractor_context` variants deterministically by seed.

### 2. Modular Evaluator Registry (`src/llm_eval/evaluators/`)
- **Deterministic Evaluators**:
  - `exact_match` & `token_f1` (SQuAD-style normalized token precision/recall/F1).
  - `json_schema` (parses raw or fenced JSON and validates Draft-7/2020-12 JSON Schema via `jsonschema`).
  - `constraints` (must-match / must-not-match regex, forbidden phrases, PII leak detection for SSN/email/credit card/phone, length bounds).
  - `tool_trajectory` (composite score over **tool-name F1**, **argument match accuracy**, and **ordered LCS sequence alignment**).
- **RAGAS-Inspired RAG Evaluators**:
  - `faithfulness` — decomposes answers into atomic sentence-level claims and verifies lexical + strict numeric grounding against retrieved contexts.
  - `context_recall` — checks coverage of ground-truth `reference_facts` across retrieved chunks.
  - `context_precision` — computes rank-aware **Average Precision (AP)** across retrieved chunks.
  - `answer_relevancy` — measures query alignment, reference coverage, and penalizes inappropriate refusals.
- **LLM-as-a-Judge & Position-Bias Mitigated Pairwise A/B (`llm_judge.py`)**:
  - `rubric_judge` — 1–5 structured rubric grading with rationale supporting live **OpenAI** / **Anthropic** (`httpx`) and a zero-cost deterministic `HeuristicJudgeBackend` for CI.
  - `PairwiseJudgeEvaluator` — mitigates LLM judge position bias by evaluating both `(A, B)` and swapped `(B, A)` orderings. If the judge prefers slot 1 in both orders, it explicitly flags `position_bias_detected=True` and resolves as a `tie` rather than silently favoring Candidate A.

### 3. Statistical Comparison & CI/CD Regression Gating
- **Bootstrap 95% Confidence Intervals & Significance Testing (`stats.py`)**:
  - Computes per-metric delta, 95% percentile bootstrap CI (`n_bootstrap=1000`), paired sign-flip permutation `p_value`, and two-sided Welch's t-test `welch_p_value` using pure Python stdlib (`math`, `random`) — zero heavyweight scientific stack required.
  - Prevents teams from chasing noisy metric fluctuations on small eval sets.
- **YAML Regression Gate Policy (`configs/gate_policy.yaml`)**:
  - Enforces absolute metric floors (`json_schema >= 0.95`, `faithfulness >= 0.80`, `tool_trajectory >= 0.85`), relative regression caps (`max_drop_vs_baseline <= 0.03`), p95 latency ceilings (`<= 2000ms`), and average cost ceilings (`<= $0.005/case`).
  - Exits `0` on `PASS` and `1` on `FAIL` for native GitHub Actions / GitLab CI gating.

---

## Quickstart

### Install & Run Tests
```bash
pip install -e .
PYTHONPATH=src python -m unittest discover -s tests -v
```

### Run End-to-End Evaluation & CI Regression Gate via CLI
```bash
# 1. Evaluate baseline v1 and candidate v2 on the RAG golden benchmark
llmeval run --dataset datasets/rag_qa_golden.yaml --target simulated:baseline-v1 --suite rag --run-id rag-v1
llmeval run --dataset datasets/rag_qa_golden.yaml --target simulated:improved-v2 --suite rag --run-id rag-v2

# 2. Statistically compare candidate vs baseline (delta, 95% bootstrap CI, p-value)
llmeval compare --baseline rag-v1 --candidate rag-v2

# 3. Enforce CI/CD gate policy and emit GitHub PR Markdown report
llmeval gate --baseline rag-v1 --candidate rag-v2 --policy configs/gate_policy.yaml --report-out reports/pr_summary.md

# 4. Generate a self-contained styled HTML report
llmeval report --run-id rag-v2 --baseline rag-v1 --policy configs/gate_policy.yaml --format html --output reports/rag_v2.html
```

### Example CLI Output (`llmeval compare` & `llmeval gate`)
```text
Comparison: simulated:baseline-v1 -> simulated:improved-v2
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Metric            ┃ Baseline ┃ Candidate ┃   Delta ┃   95% Bootstrap CI ┃ p-value ┃ Significant ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━┩
│ answer_relevancy  │   0.9240 │    0.9625 │ +0.0385 │ [+0.0000, +0.0812] │  0.2414 │     no      │
│ context_precision │   0.9167 │    0.9167 │ +0.0000 │ [+0.0000, +0.0000] │  1.0000 │     no      │
│ context_recall    │   0.9167 │    0.9167 │ +0.0000 │ [+0.0000, +0.0000] │  1.0000 │     no      │
│ faithfulness      │   0.9167 │    0.9167 │ +0.0000 │ [+0.0000, +0.0000] │  1.0000 │     no      │
│ rubric_judge      │   0.9333 │    0.9667 │ +0.0333 │ [+0.0000, +0.0667] │  0.4918 │     no      │
│ token_f1          │   0.9142 │    1.0000 │ +0.0858 │ [+0.0000, +0.1815] │  0.2449 │     no      │
└───────────────────┴──────────┴───────────┴─────────┴────────────────────┴─────────┴─────────────┘
╭──────── CI/CD Regression Gate ────────╮
│ Gate Verdict: PASS                    │
│ Policy: production-ci-regression-gate │
│ Violations: 0  |  Warnings: 2         │
╰───────────────────────────────────────╯
```

---

## FastAPI Tracking Server

Launch the tracking API locally or via Docker Compose:
```bash
llmeval serve --host 0.0.0.0 --port 8080
# or
docker compose up --build
```

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/healthz` | Service health check and stored run count |
| `POST` | `/v1/runs` | Trigger an async evaluation run (by `dataset_path` or inline `dataset`) |
| `GET` | `/v1/runs` | List persisted runs with optional `dataset_name` & `target_name` filters |
| `GET` | `/v1/runs/{run_id}` | Fetch full run summary, metrics, latency/cost stats, and per-case audit trail |
| `POST` | `/v1/runs/compare` | Run bootstrap CI & permutation/Welch comparison across two run IDs |
| `POST` | `/v1/gates/evaluate` | Evaluate a candidate (+ optional baseline) against a YAML or inline `GatePolicy` |

---

## CI/CD Integration

See [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for a ready-to-use GitHub Actions workflow that:
1. Runs the unit and integration test suite.
2. Executes baseline vs candidate runs across the RAG, Agent, and JSON golden datasets.
3. Enforces [`configs/gate_policy.yaml`](configs/gate_policy.yaml) (failing the PR check automatically on any regression).
4. Publishes the rendered Markdown summary directly to `$GITHUB_STEP_SUMMARY` and uploads HTML/Markdown artifacts.
