# Architecture — Market Movement Investigation Agents

## Core principles

1. **Detection != Explanation**: Quantitative detectors and data-quality rules run independently of any LLM.
2. **MCP tool boundary**: Read-only market, portfolio, factor, corporate-action, and news tools are exposed by an MCP server (`stdio` transport) and accessed strictly through a guarded `ToolRegistry` (allow-list, schema validation, call budget, bounded retries, trace logging).
3. **Explicit LangGraph state & routing**: Conditional transitions separate `confirmed_data_fault`, `market_sector_effect`, `issuer_event`, `mixed`, `unexplained_uncertain`, and `source_failure`.
4. **Numerical & citation grounding**: Every number cited in generated commentary must match a visible `tool_result` in the run trace; otherwise the graph triggers one bounded revision or marks the finding `unverified`/`abstained`.
5. **Offline reproducibility**: A frozen Euronext snapshot (`data/snapshots/v1`) with SHA-256 manifest, SQLite positions DB, JSONL traces, and a deterministic `replay` provider guarantee offline demos and CI tests.

## High-level workflow

```mermaid
flowchart TD
    DB["SQLite Portfolio + Frozen Snapshot"] --> DET["Quantitative Detector (0 LLM)"]
    DET --> DQ["Data Quality Check"]
    DQ --> RT{"Conditional Router (LangGraph)"}
    RT -->|"confirmed data fault"| SYN["Hypothesis Synthesis"]
    RT -->|"clean / suspect"| MKT["Market & Sector Analysis (MCP)"]
    MKT -->|"high residual / ambiguous"| NEWS["Timestamped News Retrieval (MCP)"]
    MKT -->|"pure systemic shock"| SYN
    NEWS --> SYN
    RT -->|"tool / source failure"| ERR["Bounded Recovery / Degradation"]
    ERR --> SYN
    SYN --> VER{"Numerical & Citation Verifier"}
    VER -->|"mismatch (retry <= 1)"| SYN
    VER -->|"unverified / no evidence"| ABS["Mark Uncertain / Abstain"]
    VER -->|"verified"| HITL["Human Review (HITL)"]
    ABS --> HITL
    HITL --> REP["Daily Evidence-Backed Report + JSONL / LangSmith Traces"]
```

## Provider strategy

- **`ollama`** (default): local chat & embedding inference.
- **`openai`**: OpenAI-compatible API adapter configured for DeepSeek (`https://api.deepseek.com`) or any compatible endpoint. When `OPENAI_EMBED_MODEL` is unset, retrieval relies on deterministic lexical BM25 scoring.
- **`replay`**: deterministic offline provider for CI tests, evaluation replay, and API-free demos.
