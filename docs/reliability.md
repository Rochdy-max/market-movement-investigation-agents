# Verification, recording and tracing

Run from the root after following [local setup](local-demo.md). The checked-in synthetic example uses Qwen3 4B. Run replay first. Recording explicitly replaces matching entries in the configured cache. Use a separate REPLAY_CACHE_PATH for experiments. Only one writer should use a cache at a time.

```sh
mmia investigate --date 2023-10-27 --provider replay
mmia investigate --date 2023-10-27 --provider ollama --record
pytest -q
```

## What is checked

- Apply the cutoff and a three-day lookback to the five returned documents. Keep confirmed matching issuer, sector or macro news. Filter common embedded instructions before generation. Search rank is omitted. Older developments can be missed and pattern matching cannot catch every adversarial instruction.
- Validate a structured model draft. The model may suggest market, sector, issuer or uncertainty. The system handles data faults and failures. Ambiguous multi-factor explanations currently default to caution instead of an explicit mixed classification.
- Python inserts the signed return. Verify summary and uncertainty, allowing years that occur in cited evidence. Require a matching issuer citation for issuer claims. Reject unsupported factor attributions and screen a small set of overconfident phrases. Verification cannot prove causality. A human must review the draft.
- Retry a failed evidence check once by default, then withhold. Invalid output or unavailable inference produces a labelled failure. The reported token totals cover parsed responses. Failed generations may not return usage.

## Trace and replay contract

The request fingerprint covers model tag, system instructions, ordered prompt, temperature and JSON schema. The cache stores raw responses and original token counts. It may contain rejected claims and must never be treated as an approved report. Review the cache before sharing. A changed request misses the cache. Local tools still recompute facts and the graph still verifies the draft.

| Synthesis mode | Meaning |
|---|---|
| live | Model called, with possible downstream abstention |
| recorded | Exact saved model response, verified again |
| rules_cache_miss | No usable matching recording, deterministic fallback |
| rules | Data fault or source failure handled locally |
| generation_error | Provider or draft validation failed |

For the frozen example, both final investigation objects matched after excluding synthesis mode. The [live trace](evidence/live.jsonl) took 12.31 s with 1,765 input and 217 output tokens. The [offline trace](evidence/replay.jsonl) took 0.70 s with no new tokens. Snapshot paths were shortened for portability. These are individual runs, not a benchmark. Inspect factor_attribution_rejected for Eurofins and grounding_check for Sanofi.

## Optional LangSmith

Set LANGSMITH_API_KEY in the local ignored .env file, set LANGSMITH_TRACING=true and use the endpoint for your workspace. Restart Streamlit or launch a new CLI process. Run Ollama and locate the Investigate SAN.PA and Investigate ERF.PA runs in LANGSMITH_PROJECT using the mmia_run_id metadata. The SDK hides inputs and outputs. Run identifiers, tickers, dates, timing and other metadata can leave the machine. Keep tracing disabled for private workloads. Local JSONL contains the detailed evidence.

The local langsmith event reports configured, disabled, missing_key, client_error or offline. Configured indicates client creation, not successful delivery. Cloud delivery has not been verified. Tests use the real LangGraph callback path with a mocked LangSmith client. Replay disables remote tracing even when configured.
