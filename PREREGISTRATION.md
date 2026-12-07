Written 2026-11-24T13:10:09Z, BEFORE any LLM-agent run.
LLM hill-climbing agents: 4 independent runs, identical brief (/home/claude/blind_data/BRIEF.md), 30 validation evaluations each.
Agents only receive data to Dec 2021; validation 2017-2021; test = Jan 2022 .. Oct 2026 origins, evaluated ONCE after all runs finish.
Primary reported results (headline CPI, full test):
 (1) each agent's best.py, RMSE relative to random walk at h=1,3,6,12 (report all 4, plus median);
 (2) the equal-weight average of the 4 agents' best.py forecasts ("agent ensemble"), fixed in advance.
Benchmarks: random walk, AR(BIC), ARIMA(1,0,1), VAR(2), hand-picked ridge, average of AR/ARIMA/VAR/ridge/RW (existing experiment7 definitions).
"Best benchmark" per horizon = lowest test RMSE among those (chosen with hindsight, i.e. harsh for the agent).
Tests: Diebold-Mariano (squared loss, HLN correction) vs each benchmark. Crisis windows: Ukraine targets Feb-Dec 2022, Iran war targets Mar-Oct 2026 (case studies, small n).
Earlier random-search agents (experiment7) are kept and reported alongside; nothing is dropped.

Addendum 2026-11-24T13:11:46Z, before any B-run result: crisis-adaptation extension.
2 agents (B1,B2) get data to Dec 2023 (after the 2022 Ukraine shock), validation 2019-2023, same brief otherwise.
Comparison on targets Jan 2024..Oct 2026 (origins from Jan 2024) incl. Iran-war window (targets Mar-Oct 2026):
mean of B runs ("re-researched after the shock") vs mean of A runs ("researched before the shock"), plus benchmarks.
Also compared qualitatively: what the B agents changed in their model vs the A agents (from logs/REPORT.md).

## Addendum 3 (4 Dec 2026, written before launch): no-hints ablation
- Two new agents (N1, N2), same model family, same data (to Dec 2021), same evaluator, same 30-evaluation budget.
- Brief identical to the original except the "Domain knowledge" section is deleted (no mention of base effects, food share, RBI target, fuel, or food-shock persistence).
- After both finish, their best.py are tested ONCE on Jan 2022 - Oct 2026 origins with test_eval.py, scored exactly like A1-A4.
- Results are reported whatever they are.
