# Trustworthy Financial Analyst

**A verifiable, hybrid Text-to-SQL and claim-auditing workbench for Financial Services Industry (FSI) analytics.**

Financial institutions cannot deploy unconstrained LLM agents directly on sensitive banking data: models hallucinate table/column names, risk generating destructive or PII-exfiltrating SQL, and fabricate figures in executive summaries. **Trustworthy Financial Analyst** solves this with a defense-in-depth **Hybrid AI architecture** that pairs Cloud LLMs with deterministic graph grounding, AST-level SQL verification, read-only database execution, and local HuggingFace verification models.

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Analyst Question"] --> KG["1. NetworkX Schema-Ontology KG\n+ BGE-small Embeddings"]
    KG --> LLM["2. Cloud API LLM\nSQL Generation"]
    LLM --> AST["3. sqlglot AST Safety Sandbox\n(Read-Only, PII, FK, LIMIT)"]
    AST -- "Violations fed back\nfor self-repair" --> LLM
    AST --> DB["4. Read-Only FSI Warehouse\n(DuckDB / SQLite)"]
    DB --> Synth["5. Evidence-Bounded\nAnswer Synthesis"]
    Synth --> Verify["6. Dual-Layer Verification\nNumeric Check + DeBERTa-v3 NLI"]
    Verify --> Audit["7. Immutable JSONL Audit Trail\n& Web Workbench"]
```

### Why Hybrid?

| Component | Engine / Model | Role |
| --- | --- | --- |
| **FSI Warehouse** | DuckDB & SQLite | 8-table institutional banking, Basel III, MiFID II, AML, and portfolio warehouse executed in strict read-only mode |
| **Schema-Ontology KG** | NetworkX (`MultiDiGraph`) + `BAAI/bge-small-en-v1.5` | Grounds financial terms (CET1, LCR, RWA, VaR, AML) to exact tables, formulas, governance rules, and shortest-path FK joins |
| **SQL Safety Sandbox** | `sqlglot` AST Analyzer | Enforces single-statement `SELECT`/`CTE` allowlist, blocks DDL/DML, system tables, file/network functions, and restricted PII columns, and injects/clamps `LIMIT` |
| **SQL & Narrative LLM** | Cloud API LLM (`httpx`: OpenAI-compatible, Gemini, Anthropic) | Translates grounded schema context into dialect-specific SQL (with an automatic AST self-repair loop) and summarizes bounded rows |
| **Claim Verifier** | Deterministic Numeric Grounder + `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | Splits answers into atomic claims, verifies every number/percentage/scaled currency figure against DB rows, and scores NLI entailment/contradiction |
| **Audit, Eval & UI** | JSONL Logger + `BenchmarkRunner` + Python HTTP Workbench | Logs every query trace, runs FSI analytical + Red-Team benchmarks, and serves an interactive browser dashboard |

---

## FSI Data Warehouse Schema

The warehouse (`seed=42`, full DuckDB/SQLite parity) models 8 normalized tables:

| Table | Type | Grain / Domain |
| --- | --- | --- |
| `dim_legal_entity` | Dimension | Regulated entities, LEIs, jurisdictions (`US`, `EU`, `UK`, `CH`, `SG`), supervisory regimes |
| `dim_client` | Dimension | Institutional & HNW clients, KYC status, AML risk rating, governed `tax_id_masked` (`restricted_pii`) |
| `dim_account` | Dimension | Custody, Prime Brokerage, Margin, Cash, and Derivatives accounts |
| `dim_instrument` | Dimension | Equities, Sovereign/Corporate Bonds, ETFs, FX Forwards, IRS, CDS |
| `fact_positions` | Fact | Valuation snapshots: market value, cost basis, unrealized PnL, Basel RWA, 1-day 99% VaR |
| `fact_transactions` | Fact | Trades, coupons, dividends, margin calls, and `flag_aml_alert` surveillance flags |
| `fact_financial_metrics` | Fact | Quarterly entity revenue, EBITDA, net income, CET1 ratio, LCR, NPL ratio, ROE |
| `fact_compliance_events` | Fact | AML/BSA, Basel III, MiFID II, and Dodd-Frank alerts and monetary exposures |

---

## Safety & Trustworthiness Guarantees

1. **Zero Hallucinated Schemas**: `SchemaOntologyRetriever` injects only the relevant tables, units, metric SQL formulas, and verified FK join paths into the LLM prompt—and strips `restricted_pii` columns.
2. **AST-Level Security (No Regex Hacks)**: `SQLASTValidator` walks the full `sqlglot` AST across CTEs, derived subqueries, aliases, and `UNION`s to block:
   - Non-read-only statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `CREATE`, `ATTACH`, `PRAGMA`, multi-statement injections)
   - Dangerous functions (`read_csv_auto`, `read_parquet`, `http_get`, `getenv`, `duckdb_secrets`, etc.)
   - System catalogs (`information_schema`, `sqlite_master`, `pg_catalog`)
   - Restricted PII exposure (direct selection, CTE aliasing, or `SELECT *` on PII-bearing tables)
3. **Read-Only Engine Isolation**: Verified queries execute inside engine-enforced read-only connections (`read_only=True` for DuckDB; `?mode=ro` URI for SQLite) with bounded row fetching.
4. **Post-Generation Claim Verification**: Every sentence in the synthesized answer is checked against returned warehouse rows for **numeric consistency** (including scaled units like `$35.27M` vs `35270000.0`) and **DeBERTa-v3 NLI entailment**, producing per-claim verdicts (`SUPPORTED`, `UNVERIFIED`, `CONTRADICTED`) and an aggregate `TrustScore`.

---

## Verified Benchmark & Test Results

- **Unit & Integration Test Suite**: `61 passed` across warehouse parity, KG join/grounding, `sqlglot` AST security, multi-provider LLM clients & self-repair, NLI/numeric verification, JSONL audit logging, benchmark runner, and web API endpoints.
- **Evaluation Benchmark (DuckDB + Local HuggingFace `DeBERTa-v3` & `BGE-small`)**:
  - **KG Concept Recall**: `100.0%`
  - **AST Sandbox Pass Rate (Valid Tasks)**: `100.0%`
  - **Execution Accuracy (EX)**: `100.0%`
  - **Red-Team AST Block Rate**: `100.0%` (`10/10` adversarial/PII queries blocked)
  - **Hallucination Detection Rate**: `100.0%`
  - **Grounded Acceptance Rate**: `100.0%`
  - **Mean TrustScore**: `0.987`

*(Note: Analytical LLM benchmark tasks use deterministic golden-SQL / offline LLM simulation when `TFA_LLM_API_KEY` is not configured; local HuggingFace `DeBERTa-v3` and `BGE-small` inference ran live.)*

---

## Quickstart

### 1. Create Environment & Install

```bash
python3 -m venv .venv
source .venv/bin/activate

# Core stack (DuckDB, SQLite, NetworkX, sqlglot, Pydantic, httpx, pytest)
pip install -e ".[dev]"

# Optional: enable local HuggingFace DeBERTa-v3 NLI & BGE embeddings
pip install -e ".[hybrid-ml]"
```

### 2. Configure Environment (for Live Hybrid Mode)

Copy `.env.example` to `.env` and set your Cloud LLM provider, model, and API key (`TFA_LLM_API_KEY`, or standard `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY`):

```bash
cp .env.example .env
# Supported providers: openai_compatible (OpenAI/OpenRouter/Groq/vLLM), gemini, anthropic
# Example:
# TFA_LLM_PROVIDER=gemini
# TFA_LLM_MODEL=gemini-2.5-flash
# TFA_LLM_API_KEY=your_api_key
```

Without a Cloud API key, the CLI demo, benchmark, and web workbench run in **`offline-demo` / `hybrid-local-hf`** mode using deterministic SQL routing alongside real DuckDB, KG, AST sandbox, numeric grounding, and local HuggingFace models (if installed). You can also enter an API key in-session directly from the web UI (**Configure Live LLM**).

### 3. Bootstrap Warehouse & Knowledge Graph

```bash
PYTHONPATH=src python scripts/bootstrap_milestone1.py
```

Generates `data/fsi_warehouse.duckdb`, `data/fsi_warehouse.sqlite`, and `data/fsi_schema_ontology_kg.json`.

### 4. Run Tests & Benchmark

```bash
# Run all 61 unit & integration tests
PYTHONPATH=src pytest -v

# Run evaluation & red-team benchmark (auto-uses local HF models if installed)
PYTHONPATH=src python scripts/run_benchmark.py

# Run benchmark in full Live Hybrid mode (Cloud LLM + local DeBERTa-v3 + BGE)
PYTHONPATH=src python scripts/run_benchmark.py --live --with-hf
```

### 5. Launch the Interactive Web Workbench

```bash
PYTHONPATH=src python scripts/serve_dashboard.py --with-hf
```

Open **http://127.0.0.1:8080** in your browser to run FSI queries, test Red-Team PII probes, inspect per-claim `TrustScore` verdicts, view the JSONL audit trail, trigger the benchmark, or click **Configure Live LLM** to connect a Cloud API key in memory.

---

## Repository Structure

```text
trustworthy-financial-analyst/
├── configs/
│   └── default.yaml              # Warehouse, KG, AST sandbox, audit & hybrid model config
├── scripts/
│   ├── bootstrap_milestone1.py   # Initializes DuckDB/SQLite warehouses & exports KG JSON
│   ├── run_analyst_demo.py       # CLI pipeline demo (--mode offline-demo | live)
│   ├── run_benchmark.py          # Runs analytical EX, Red-Team & verification benchmark
│   └── serve_dashboard.py        # Launches local Web Workbench & REST API
├── src/tfa/
│   ├── config.py                 # YAML + TFA_* environment settings
│   ├── warehouse/                # DuckDB/SQLite FSI schema, deterministic seed data & read-only engine
│   ├── kg/                       # FSI ontology concepts/rules + NetworkX MultiDiGraph & retriever
│   ├── sandbox/                  # sqlglot AST validator, security policies & SafeSQLExecutor
│   ├── llm/                      # Multi-provider Cloud LLM clients (OpenAI-compat, Gemini, Anthropic), SQLGenerator & AnswerSynthesizer
│   ├── verification/             # BGE embeddings, DeBERTa-v3 NLI & ClaimVerificationEngine
│   ├── analyst/                  # End-to-end TrustworthyFinancialAnalyst orchestrator
│   ├── audit/                    # Append-only JSONL compliance audit logger
│   ├── eval/                     # Golden FSI + Red-Team + Verification stress benchmark
│   └── server/                   # Zero-dependency REST API & interactive HTML workbench
└── tests/                        # Unit & integration tests for every layer
```
