# Architecture — Market Movement Investigation Agents

## Core principles

1. **Detection != Explanation**: Quantitative detectors and data-quality rules run independently of any LLM.
2. **MCP tool boundary**: Read-only market, portfolio, factor, corporate-action, and news tools are exposed by an MCP server (`stdio` transport) and accessed strictly through a guarded `ToolRegistry` (allow-list, schema validation, call budget, bounded retries, trace logging).
3. **LangGraph routing**: quality faults and unavailable tools bypass downstream research. All other cases compare market, sector and issuer evidence before synthesis.
4. **Numerical & citation grounding**: Every number cited in generated commentary must match a visible `tool_result` in the run trace; otherwise the graph triggers one bounded revision or marks the finding `unverified`/`abstained`.
5. **Offline reproducibility**: A frozen Euronext snapshot (`data/snapshots/v1`) with SHA-256 manifest, SQLite positions DB, JSONL traces, and a deterministic `replay` provider guarantee offline demos and CI tests.

## High-level workflow

```mermaid
flowchart TD
    DET[Flagged security] --> DQ[Data quality]
    DQ -->|Clean or suspect| M[Market]
    DQ -->|Confirmed fault or error| S[Synthesis]
    M -->|Shared decomposition| SEC[Sector]
    M -->|Error| S
    SEC --> I[Issuer news]
    I -->|Evidence or error| S
    S --> V[Verification]
    V -->|Failed and budget remains| S
    V -->|Passed or exhausted| H[Pending human review]
    H --> R[Draft and trace]
```

## Handoffs

One graph invocation per flagged security shares a typed InvestigationState. Each node returns updates. The transition stored in state is also logged and drives routing. The default path uses three read-only MCP calls.

1. Data quality validates check_data_quality. A confirmed fault or unavailable source leads to deterministic reporting without inference.
2. Market calls decompose_factor_move. Sector reuses that validated result including peer returns. Directionally aligned components receive their share of absolute component magnitudes as support.
3. Issuer searches search_news_snapshot up to the investigation cutoff. Its indicator records whether confirmed issuer coverage exists. This binary indicator and the factor shares are different evidence measures, not calibrated probabilities. Do not rank them against each other.
4. Synthesis passes the three assessments, factors, detector output and articles to a single local model. Replay runs recorded completions through the same checks. Missing entries use explicitly labelled rules. Market and sector attribution requires a dominant, directionally aligned component. Otherwise the system abstains. A failed grounding check retries generation without repeating research.
5. Verification checks summary numbers and citation IDs. Issuer attribution additionally requires a cited, confirmed article covering the security. Default budget is one revision. Failed drafts are withheld. These checks cannot prove causal claims.
6. Human review ends the graph with a pending draft. The reviewer records an independent decision in Streamlit and SQLite. There is no blocking graph interrupt or automatic approval.

Run `mmia investigate --date 2023-10-27 --provider replay` and open Agent path → Agent handoffs in Streamlit. Run `pytest -q tests/test_workflow_routes.py` for simulated failures and revision paths.

## Provider strategy

- **`ollama`** (default): local chat & embedding inference.
- **`openai`**: OpenAI-compatible API adapter configured for DeepSeek (`https://api.deepseek.com`) or any compatible endpoint. When `OPENAI_EMBED_MODEL` is unset, retrieval relies on deterministic lexical BM25 scoring.
- **`replay`**: deterministic offline provider for CI tests, evaluation replay, and API-free demos.
