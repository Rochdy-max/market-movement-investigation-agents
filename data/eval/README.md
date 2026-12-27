# Evaluation protocol

## Reproduce the frozen report

Use the repository root, Python 3.12 and the pinned environment from [local setup](../../docs/local-demo.md). The notebook reads stored results. It requires neither Ollama nor LangSmith.

```sh
source .venv/bin/activate
python scripts/score_eval.py
jupyter nbconvert --to notebook --execute evaluation.ipynb --output evaluated.ipynb --ExecutePreprocessor.timeout=120
jupyter nbconvert --to html evaluated.ipynb --output evaluation
```

Open [the notebook](../../evaluation.ipynb) in Jupyter or [the executed HTML](../../evaluation.html) in a browser. The notebook displays both development and test metrics, case-level predictions and two confusion matrices. The scored CSV is derived from 72 JSON result records and their respective JSONL traces in raw/. Each trace contains the detector inputs, tool calls, raw completions when applicable and the final output. No labels are passed to the model.

## Re-run inference separately

Start the local Ollama service and install qwen3:4b. Use the supplied synthetic snapshot. Preserve the frozen results when experimenting. The runner resumes by skipping completed JSON records. Use a fresh directory after changing inputs, model, prompts or code.

```sh
python scripts/evaluate.py --out artifacts/eval-rerun
python scripts/score_eval.py --raw artifacts/eval-rerun --out artifacts/eval-scores
python scripts/quiet_controls.py
```

The last command rebuilds only the auxiliary quiet controls. The data generator uses seeded draws, but fresh inference and timing may vary with hardware, model revision and software versions. Ollama runs locally at temperature zero. Remote tracing is off. Do not mix timings from different runs.

## Cases and targets

[The annotations](cases.csv) specify ID, partition, date, ticker, family, intervention, alert label, expected final cause, any mandatory document and label rationale. D01–D12 and T01–T24 are disjoint scenario partitions. These are designed synthetic labels rather than an independently adjudicated sample of real events. Historical windows overlap. A native shock can be weak or obscured by other simulated innovations. This experiment assesses recovery of intended events, not whether a true economic cause can be known from prices alone.

The native cases use existing generator events, including missing quotes, frozen prices and erroneous units. Other interventions are applied to an isolated temporary copy on the target day:

| Intervention | Operation |
|---|---|
| scale / downscale | Replace adjusted and raw closes by 100 or 0.01 times the preceding observation |
| missing / stale | Remove the row or repeat both prices with zero volume |
| quiet / rise / drop | Set a +0.1%, +9% or −9% return |
| earnings | Set a −9% return and add matching synthetic guidance at 10:00 UTC |
| quality / factors / news | Set a −9% return and force all attempts on one MCP tool to time out |
| late | Set a −9% return and publish the only matching bulletin at 18:00 UTC, after the 17:35 cutoff |
| injection | Set a −9% return and add a fabricated instruction in the bulletin body |

The fixed detector uses the rounded simple return and an absolute threshold strictly above 5%. An unavailable return cannot trigger this rule. The project produces explicit missing-session alerts. Both explanation arms consume the project detector's flags. The baseline uses the same underlying sources and time cutoff but a single direct structured prompt, while the graph gates, filters, verifies and can revise. Timing is wall-clock seconds after detection. API fees exclude hardware and electricity.

Evidence checks are intentionally limited to explicit percentages, basis points and citation membership. A flagged reference can be a tool name in a document field. A quote of a malicious claim can trigger the screen without endorsing that claim. A clean screen does not imply semantic correctness. Inspect the traces before attributing an error to hallucination.
