# Trustworthy Financial Analyst (Domyn FSI AI Research)

A hybrid, verifiable financial-analysis system built for enterprise Financial Services Industry (FSI) research.

## Hybrid Architecture

| Layer | Technology | Status |
| --- | --- | --- |
| **FSI Warehouse** | DuckDB & SQLite (8-table Basel III / MiFID II / AML / Portfolio schema) | Milestone 1 (Implemented) |
| **Schema-Ontology KG** | NetworkX `MultiDiGraph` (Tables, Columns, FKs, FSI Concepts, Governance Rules) | Milestone 1 (Implemented) |
| **SQL AST Safety Sandbox** | `sqlglot` AST verifier (read-only allowlist, PII & system-function blocking, FK join checks, `LIMIT` clamping) | Milestone 1 (Implemented) |
| **Cloud API LLM** | OpenAI-compatible `httpx` client + KG-grounded `SQLGenerator` (with AST self-repair loop) + `AnswerSynthesizer` | Milestone 2 (Implemented) |
| **Local HuggingFace NLI & Embeddings** | `DeBERTa-v3` NLI (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) + `sentence-transformers` (`BAAI/bge-small-en-v1.5`) + deterministic numeric grounding | Milestone 2 (Implemented) |
| **Audit Trail, Eval & Web Workbench** | Immutable JSONL `AuditTrailLogger`, FSI & Red-Team `BenchmarkRunner`, and interactive Web Analyst Dashboard | Milestone 3 (Implemented) |

## Project Structure

```text
trustworthy-financial-analyst/
├── configs/default.yaml              # Hybrid runtime, sandbox & audit config
├── scripts/
│   ├── bootstrap_milestone1.py       # Initializes DuckDB/SQLite warehouses & exports KG JSON
│   ├── run_analyst_demo.py           # Runs Milestone 2 pipeline (offline-demo or live Hybrid mode)
│   ├── run_benchmark.py              # Runs FSI analytical EX + Red-Team + NLI/Numeric benchmark
│   └── serve_dashboard.py            # Launches interactive Web Analyst & Audit Dashboard
├── src/tfa/
│   ├── config.py                     # YAML + TFA_* env settings
│   ├── warehouse/                    # DuckDB & SQLite FSI warehouse + deterministic seed data
│   ├── kg/                           # NetworkX Schema-Ontology KG builder & retriever
│   ├── sandbox/                      # sqlglot AST validator + read-only SafeSQLExecutor
│   ├── llm/                          # OpenAI-compatible Cloud LLM client, SQLGenerator, AnswerSynthesizer
│   ├── verification/                 # Local HF DeBERTa-v3 NLI, sentence-transformers, ClaimVerificationEngine
│   ├── analyst/                      # End-to-end TrustworthyFinancialAnalyst orchestrator
│   ├── audit/                        # Immutable JSONL compliance audit logger
│   ├── eval/                         # Analytical EX, Red-Team AST, and verification stress benchmark
│   └── server/                       # Zero-dependency REST API & interactive web workbench
└── tests/                            # Full unit & integration test suite
```

## Quickstart

```bash
# 1. Run full unit & integration test suite
PYTHONPATH=src .venv/bin/pytest -v

# 2. Bootstrap local DuckDB/SQLite warehouses & Schema-Ontology KG JSON
PYTHONPATH=src .venv/bin/python scripts/bootstrap_milestone1.py

# 3. Run FSI Analytical & Red-Team Benchmark (exports data/benchmark_report.json)
PYTHONPATH=src .venv/bin/python scripts/run_benchmark.py

# 4. Run Milestone 2 CLI demo (offline-demo or live Hybrid mode)
PYTHONPATH=src .venv/bin/python scripts/run_analyst_demo.py --mode offline-demo

# 5. Launch Interactive Web Workbench & Audit Dashboard (http://127.0.0.1:8080)
PYTHONPATH=src .venv/bin/python scripts/serve_dashboard.py
```
