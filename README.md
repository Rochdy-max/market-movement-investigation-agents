# Market Movement Investigation Agents

Multi-agent system that investigates unusual movements in a fictional Euronext equity portfolio.
It separates **quantitative anomaly detection (0 LLM)** from **LLM-assisted evidence explanation**, exposes read-only data tools over **MCP (stdio)**, orchestrates investigations with **LangGraph** (shared state, conditional routing, bounded execution, human review), and logs inspectable **JSONL + optional LangSmith traces**.

> **Out of scope:** trade execution.

## Local demonstration

Follow the [tested Python 3.12 walkthrough](docs/local-demo.md) for setup, Ollama inference and Streamlit. Open [demo.ipynb](demo.ipynb) with the same environment to inspect the detector and tool outputs.

See [recording, verification and LangSmith setup](docs/reliability.md).

## Architecture overview

See [docs/plan.md](docs/plan.md) for the project roadmap, [docs/architecture.md](docs/architecture.md) for the full diagram and design decisions, and [docs/data_card.md](docs/data_card.md) for the Euronext dataset (extending the team's P18 anomaly-detection notebook).

```text
src/mmia/
  config.py          Environment-backed settings (.env)
  schemas/           Shared Pydantic contracts (portfolio, anomaly, evidence, report, state)
  data/              SQLite portfolio DB, Euronext calendar, offline snapshot generator, Yahoo fetcher
  detection/         Quantitative detectors (0 LLM) + data-quality rules (from P18 + sector factor)
  providers/         LLM adapters: ollama (default), openai (DeepSeek-compatible), replay (offline)
  mcp/               Read-only MCP server (stdio) and async client adapter
  tools/             Validated ToolRegistry with allow-list, call budget, retries, tracing
  skills/            Reusable domain skills (>= 3) and registry
  graph/             LangGraph workflow, shared state, conditional routing, HITL hook
  observability/     Redacted JSONL tracer, LangSmith toggle, cost & latency tracking
  reporting/         Markdown / JSON daily report builder
  cli.py             CLI entry point (mmia)
```

## Quickstart

Use Python 3.11+ (tested with `uv` or `venv`):

```powershell
# Using uv (recommended for reproducible uv.lock)
uv venv
.venv\Scripts\Activate.ps1
uv pip install -e ".[all]"

# Or standard pip
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[all]"
```

Copy `.env.example` to `.env` and select your provider:

- **Offline deterministic replay (no model/key needed):** `LLM_PROVIDER=replay`
- **Local Ollama (default):** `LLM_PROVIDER=ollama` (`ollama pull qwen3:4b`)
- **DeepSeek / OpenAI-compatible:** `LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://api.deepseek.com`, `OPENAI_API_KEY=<your-key>`, `OPENAI_MODEL=deepseek-chat`
- **Dedicated `llama-server` embeddings (decoupled from chat LLM):** set `EMBED_PROVIDER=llama_server` (or `auto`) and `LLAMA_SERVER_URL=http://llama-server:8080` (inside Dev Container) or `http://localhost:8080` (host). Supports both `/v1/embeddings` and native `/embedding`.

### Dev Container (isolated Linux environment)

Open the repo in VS Code / Antigravity and choose **Reopen in Container** (uses `.devcontainer/devcontainer.json` + `.devcontainer/docker-compose.yml`).
To start the optional GPU `llama-server` embeddings container alongside it:

```bash
# Optional: point LLAMA_MODELS_DIR to your local GGUF folder
LLAMA_MODELS_DIR=../../../TD4/lab-06-advanced-rag-graphrag/models \
  docker compose -f .devcontainer/docker-compose.yml --profile embeddings up -d llama-server
```

> **Never commit `.env` or API keys.**

## CLI commands

```powershell
# 1. Generate local frozen snapshot (v1) + SQLite fictional portfolio
mmia init-data

# 2. Optional: refresh market prices from Yahoo Finance (requires internet + .[yahoo])
mmia fetch-yahoo --output data/snapshots/yahoo_v1

# 3. Inspect tools exposed by the MCP server
mmia list-tools

# 4. Run quantitative anomaly detection (0 LLM)
mmia detect --date 2023-10-27

# 5. Run a full investigation workflow (MCP + LangGraph + JSONL trace)
mmia investigate --date 2023-10-27 --provider replay
```

To inspect the MCP server interactively:

```powershell
mcp dev src/mmia/mcp/server.py
```

## Tests

```powershell
pytest
```

## Provenance & reuse

The Euronext calendar, calendar/stale-price rule checks, robust volatility (`1.4826 * MAD`), rolling market model, Hampel filter, and offline GARCH synthetic market generator are adapted and extended from the team's prior P18 notebook (`detection_anomalies_P18.ipynb`, Euronext CAC 40: `TTE.PA`, `BNP.PA`, `SAN.PA`), expanded here with a 12-stock, 4-sector Euronext portfolio, corporate actions, timestamped news, and fault injection.

## Quantitative detection

See the [P18 comparison and reproduction steps](docs/detection-comparison.md).

## Evaluation

Open the [executed evaluation notebook](evaluation.ipynb) or [HTML report](evaluation.html). It compares a fixed 5% detector with the project detector, then a single local Qwen3 call with the guarded LangGraph workflow on the same alerts. The [evaluation protocol](data/eval/README.md) describes the 36 annotated scenarios, frozen outputs, metrics and fresh-run commands. Run `python scripts/score_eval.py` to recompute the tables without network access.
