# LLM research agents that hill-climb India inflation forecasts

Code and data for the blog post *The Self-Taught Economist: LLM Agents That Forecast India's Inflation Better* (Study Oriented Project, BITS Pilani).

Autonomous LLM agents (Claude Opus 5.5) write, test and refine forecasting programs for India's headline CPI inflation. They only ever see data up to December 2021. Their final programs are then tested once on January 2022 to October 2026, against standard econometric benchmarks.

**Headline result.** The table shows test RMSE relative to the random walk.

| | 1m | 3m | 6m | 12m |
|---|---|---|---|---|
| LLM agents (average of 4 independent runs) | 0.68 | 0.71 | 0.67 | 0.62 |
| Best of 5 pre-registered benchmarks | 0.91 | 0.96 | 0.90 | 0.73 |
| Best of all 11 conventional models (incl. seasonal ARIMA and random forest), chosen with hindsight | 0.69 | 0.74 | 0.75 | 0.64 |

- Averaged across horizons, all 4 runs rank above every conventional model.
- Gains are significant against the standard benchmarks at 1 month, but not against the hindsight-best of all 11.

The full numbers are in `results/`, and the blog post explains them with caveats.

## Layout
| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | Evaluation plan, written before any LLM run |
| `TEST_RUN_TIMESTAMP.txt` | When the one-shot test was run |
| `harness/` | Agent brief, validation-only evaluator and starting program. Also the Dec-2023 variant for the crisis-adaptation runs |
| `agents/<run>/` | Each run's final program (`best.py`), log (`log.jsonl`) and every submitted version (`history.zip`) |
| `research_logs/` | Readable tables of each run: score per step plus the agent's own hypothesis note |
| `agent_final_reports.md` | Each agent's own summary of its final model, discoveries and caveats |
| `evaluation/` | One-shot test runner (`test_eval.py`), analysis (`analyze.py`, `analyze_B.py`, `robust.py`), figures and animation |
| `results/` | Result tables (CSV) and cached forecasts (npz) |
| `figures/` | Blog figures and the walk-forward GIF (`figures/blog/` holds the images used in the post) |
| `data/` | `full_data.csv`, the monthly panel to Oct 2026, plus the truncated copies the agents saw |
| `earlier_phase.zip` (unzip to `earlier_phase/macro_agent/`) | Earlier work: benchmarks (`core.py`, `experiment7.py`), the random-search agent and raw data. The benchmark forecasts used in the final comparison come from `experiment7.py` |

## Data
- MoSPI CPI, All India Combined:
  - official YoY inflation
  - index levels, base 2012 to Dec 2025 and base 2024 from Jan 2026
  - Apr-May 2020 imputed by NSO
- FRED: Brent (DCOILBRENTEU) and INR/USD (DEXINUS), averaged to monthly.

## Reproduce
```
pip install numpy pandas scipy statsmodels matplotlib
unzip earlier_phase.zip && python earlier_phase/macro_agent/experiment7.py   # benchmarks + random-search agent (writes cache and preds7)
python evaluation/test_eval.py A1=agents/a1/best.py A2=agents/a2/best.py A3=agents/a3/best.py A4=agents/a4/best.py B1=agents/b1/best.py B2=agents/b2/best.py
python evaluation/extra_bench.py; python evaluation/analyze.py; python evaluation/analyze_B.py; python evaluation/robust.py
python evaluation/figs2.py; python evaluation/figs3.py; python evaluation/figs4.py; python evaluation/anim.py; python evaluation/anim_pipeline.py
```
The scripts use absolute paths from the original workspace (`/home/claude/...`). Edit the path constants at the top of each script, or recreate that layout, before running.

To run a new agent, give an LLM agent with shell access `harness/BRIEF.md` and a workspace folder. It submits programs with `python harness/evaluate.py --ws <folder> --prog <file.py> --note "<hypothesis>"`.

## Independent audit

`evaluation/audit_independent.py` (run from the repo root) checks the experiment end to end: it rebuilds the dataset from `data/raw/` and confirms the agents' data files match it exactly, re-scores all 105 logged attempts (0 mismatches), re-runs each final program with a fresh module per forecast to rule out hidden look-ahead (identical scores), and recomputes all 1,260 test forecasts (0.00 difference). Output: `results/audit_output.txt`.

## No-hints ablation (added 4 Dec 2026, pre-registered in PREREGISTRATION.md, Addendum 3)
Agents N1 and N2 (Claude Opus 5.5, the same model as A1-A4 and B1-B2) got the same brief minus its domain-knowledge section (`harness/BRIEF_no_hints.md`). Test error, Jan 2022 to Oct 2026, overall: no-hints ensemble 0.668 vs original ensemble 0.670 vs seasonal ARIMA 0.751. See `results/results_N.csv`.
