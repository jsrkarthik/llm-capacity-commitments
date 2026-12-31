# Token Budgets Are Not Capacity — data, code and prediction record

Everything behind the paper *Token Budgets Are Not Capacity: Measuring LLM Serving Commitments
Across Context Tiers, Mixes, and Shifts* (Karthik Jeevanige): the raw measurement archives, the
measurement client, the analysis that produces every number, table and figure, and the dated
record of the predictions that were written down before the validation runs.

## Rebuild the paper's numbers

    bash reproduce.sh

Needs bash, tar, Python 3.10+ with numpy, scipy and matplotlib, and pdflatex for the PDF. The
script checks the archive checksums, unpacks them into `data/`, and rewrites `results.json`,
`mechanism.json`, `tables/*.tex`, `fig/*.pdf` and `paper/main.pdf`.

## What is here

| Path | Contents |
|---|---|
| `archives/` | One archive per measurement run, exactly as produced on the GPU machine, with `SHA256SUMS`. Each holds the plan used, server log, environment record, and for every load level the per-request log (`requests.jsonl`), server gauges and a summary. |
| `predictions/AMENDMENT_4_2026-12-27.md` | The record written on 27 December 2026, after run A and before runs B, C and D: the stall line, seven predictions with pass/fail conditions, and the analysis rules. Unedited. |
| `measurement/` | The load-generating client (`v2_measure.py`), its checker, the measurement protocol, the exact plan of each run (`plans/`), and the script that starts the server. |
| `scripts/` | `pool.py` (capacities, rule scores, mix and shift summaries), `mechanism.py` (do short requests fail when they arrive while a long prompt is being read?), `abandon.py` (what the server does with abandoned requests), `tables.py`, `figs.py`. |
| `src/dcap/` | The hardware estimate (Eq. 1 of the paper). |
| `paper/` | LaTeX source, tables and figures. |
| `results.json`, `mechanism.json` | Output of the analysis, as used in the paper. |

## Runs

| Run | Archive | GPU | Model | Prefix caching | Role |
|---|---|---|---|---|---|
| A | `runA_L40S_llama_2026-12-27T0218Z` | NVIDIA L40S | Llama-3.1-8B | off | exploratory |
| B | `runB_L40S_qwen_2026-12-28T0451Z` | NVIDIA L40S | Qwen2.5-7B-Instruct | off | validation |
| C | `runC_L40S_llama_caching_2026-12-28T2336Z` | NVIDIA L40S | Llama-3.1-8B | on | validation |
| D | `runD_H100_llama_2026-12-31T1034Z` | NVIDIA H100 | Llama-3.1-8B | off | validation |

The time in each archive name is when the archive was packed (UTC). Inside each archive,
`pilot/env.json` and the server log carry the run's own start time. In the scripts the runs are
called L1, L2a, L2b and H1.

## Where to find things the paper refers to

- Unloaded first-token times, including the five individual requests behind each median:
  `data/<run>/<gpu>/pilot/zero_load.json` (medians) and `zero_load_requests.jsonl` (each request), after unpacking.
- Every load level tried for every tier and mix, with arrival and pass counts:
  `data/<run>/<gpu>/pilot/points/<name>/point.json`.
- Shift experiments: `data/<run>/<gpu>/pilot/shifts/<name>/`.

## Notes

- The prediction record is kept by the author; it was not registered with a third party. The
  archive timestamps are the evidence for the order of events.
- The author's internal planning notes are not included.
- The author is an inventor on a pending patent application concerning tier-aware capacity
  provisioning.
