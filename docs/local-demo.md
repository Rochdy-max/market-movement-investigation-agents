# Local investigation walkthrough

From the repository root with Python 3.12 and uv, run the following in a POSIX shell.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-lock.txt
uv pip install --no-deps -e .
export EMBED_PROVIDER=none
export REQUEST_TIMEOUT_SECONDS=120
pytest -q
mmia init-data
mmia detect --date 2023-10-27
mmia investigate --date 2023-10-27 --provider replay
```

The snapshot is fictional. Replay reuses recorded responses for matching requests. On a miss it labels the rule-based fallback. See [verification and tracing](reliability.md). Leave embeddings disabled for lexical retrieval.

Start Ollama in a separate terminal with `ollama serve` if it is not already running. On the original development Mac the executable is `.venv/ollama/ollama`. A fresh environment requires a separate Ollama installation.

```sh
ollama pull qwen3:4b
mmia investigate --date 2023-10-27 --provider ollama
streamlit run app.py --server.address localhost
```

Select the saved report for 27 October 2023. Inspect the Sanofi article timestamp and compare the Eurofins evidence. Check actual token usage, tool results and verification status before accepting any explanation. Under Review, select the security and record a decision. Decisions are stored in the local SQLite database. Draft exports do not include reviewer decisions.

## Regression case

In the first live run, Qwen3 expressed a decimal return of -0.19376 as -0.19376%. The correct rounded value is -19.38%. The original verifier treated raw decimals and converted percentages as interchangeable. The application now formats the return from the detector and checks signed percentages against named fields to within half a hundredth of a percentage point. This does not establish that a news event caused a price change. Human review remains necessary.

## Dashboard walkthrough

Launch from the project root so Streamlit loads the theme in .streamlit/config.toml. Select Offline replay and 27 October 2023, then click Investigate. Use Saved investigation to compare previous runs. The selected report determines the session, not the input date for a future run.

1. **Overview** — Read the portfolio and benchmark returns. The synthetic basket lost 1.82% while the CAC 40 gained 0.19%. Active return is their difference in basis points. Healthcare contributed about −223 bp, partly offset by the three other sectors. Filter Holdings to Healthcare to identify the largest contributor. Filtering affects only the table.
2. **Price analysis** — Select Sanofi. The diamond marks the investigated close. Switch to Eurofins and inspect the sector-adjusted residual. Drag to zoom and double-click to reset. Chart windows cover 20, 60, 120 or 250 observations.
3. **Evidence** — Compare the Sanofi article and publication time with the Eurofins abstention. Inspect the verification details and synthesis mode.
4. **Agent path** — Select ERF.PA. Hover over the steps and read the rejected market attribution. The path uses actual logged transitions, including repeated steps. Metrics cover the whole run. Replayed responses consume no new inference tokens.
5. **Review & export** — Select the security, record a decision and download the report with review history. Draft Markdown, full holdings CSV and trace JSONL are also available. Check the trace for local paths before external sharing.

### Calculation assumptions

The dashboard uses adjusted closes from the currently configured snapshot, including only observations through the selected day. It uses the stored portfolio weights throughout the chart window with daily rebalancing and no transaction costs. Holdings contributions equal weight times daily simple return times 10,000. The portfolio and benchmark start at 100 on the first shared chart date. Missing security returns prevent a portfolio return from being shown. The comparison restarts after gaps. The chart is a simulation, not a reconstruction of actual trades. Keep the snapshot and SQLite weights unchanged when reviewing archived reports.
