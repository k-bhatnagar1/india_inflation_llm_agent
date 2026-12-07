# Final reports returned by the agents (condensed)

The sandbox blocked sub-agents from writing REPORT.md files, so each agent returned its report as text. These are condensed, faithful summaries of those reports. The exact per-step record is in `research_log_*.md` and `agents/*/log.jsonl`.

## A1 (data to Dec 2021). Final validation 0.674 (h1 0.666, h3 0.702, h6 0.662, h12 0.668)
**Model:**
- Headline is split into food (w = 0.4586) and an implied non-food index, N = (I - 0.4586F)/0.5414.
- Food is a random walk in level that drifts at the 4% target, plus seasonality, with no momentum.
- Non-food starts from its last-12-month rate minus past oil pass-through, which reverts to 4% at rho 0.90 per month. The oil term is 0.03 x the 12-month change in log Brent priced in rupees.
- YoY comes from the projected index over the known base, so the base effect is exact.
- Seasonal factors use a 2x12 moving average over 8 years and exclude the lockdown months. They are shrunk by n/(n+1), half monthly means and half a 3-harmonic Fourier fit.

**Discoveries, in A1's words (paraphrased):**
- Removing past oil from the non-food rate was the biggest late gain, because a one-off price-level shift otherwise gets extrapolated as lasting inflation.
- Strong anchoring to 4% helps, and food momentum is worthless.
- Building YoY from the index path gives exact base effects.

**Rejected:**
- food relative-price reversion (0.874, h12 at 1.02)
- anchor blending
- forward oil pass-through
- median, recency-weighted and Fourier-only seasonals

**Caveat it raised:** heavy reliance on the 4% anchor. If inflation stays above target for long, h = 6-12 forecasts will be biased low.

## A2. Final 0.654 (h1 0.624, h3 0.695, h6 0.660, h12 0.640)
**Model:**
- Food month-on-month = seasonal factor + 4%/12, plus a one-month carry-over of last month's seasonally adjusted surprise, decaying at 0.3.
- Non-food = seasonal factor + a 24-month core trend with oil stripped out (beta 0.02, spread over two months), decaying to 4% at 0.95 per month.
- Seasonal factors use a 2x12 moving average with empirical-Bayes shrinkage.

**Discoveries:**
- Food is the opposite of core: food shocks must return to target almost immediately. This was the biggest single gain, 0.806 to 0.725.
- Core is slow, and oil must be removed from it first.
- Careful seasonal estimation pays.

**Rejected:**
- food level reversion
- anchor blend
- median seasonals
- a 50/50 mix with ARIMA at h of 6 or more
- persistent food trend
- rupee pass-through

**Caveats:** the fixed 4% anchor, and a CPI base change would invalidate the 0.4586 weight.

## A3. Final 0.671 (h1 0.627, h3 0.727, h6 0.677, h12 0.657)
**Model:**
- Started headline-only (0.820), then split food and non-food (0.764).
- Seasonal factors use a symmetric 2x12 filter with outliers capped at 2.5 robust standard deviations, plus noise-based shrinkage.
- Food is an AR(1) around 4%, with phi re-estimated each time and clipped to [0, 0.6]. Half of the food level gap against its 6-month line is treated as a transient spike that unwinds at 25% a month.
- Core is a long-memory trend (half-life 24 months) that reverts to 4% with an 18-month half-life.

**Discoveries:**
- Model the index level, not YoY, and get the seasonal factors right.
- Food is close to white noise around target, and part of each spike unwinds.
- Core is a slow-moving level pulled toward 4%.

**Rejected:**
- recency-weighted seasonals
- slower food reversion
- food anchored to core
- FX pass-through

## A4. Final 0.688 (h1 0.629, h3 0.724, h6 0.700, h12 0.704)
**Model:**
- Food and non-food index paths.
- Seasonal factors shrunk by n/(n+2).
- Anchor is the pure 4% target. The 12-month SA momentum minus 4% fades at 0.5 per month for food and 0.8 for non-food.
- Plus last month's food surprise, carried over at 0.3.

**Discoveries:**
- The food/non-food split is essential. Headline-only scored 0.727 against 0.692.
- The 4% anchor wins at long horizons, and every change adding persistence hurt.
- The 2014-16 training era misleads on dynamics: food error correction was strongly significant there and the worst idea on validation.

**Rejected:**
- median seasonals
- error correction
- fuel pass-through
- Fourier-only seasonals
- headline-only model

## B1 (data to Dec 2023, validation 2019-23). Final 0.675 (h1 0.643, h3 0.742, h6 0.678, h12 0.642); ARIMA 0.830
**Model:**
- Food/non-food index path with recency-weighted seasonals (4-year half-life).
- Food is an AR(2) on seasonally adjusted month-on-month change, refitted robustly at each forecast date.
- Non-food is a 24-month trend reverting with a 12-month half-life.
- **The anchor is the expanding historical mean of headline YoY since 2014 (about 5%), not 4%.**

**Discoveries:**
- The anchor level drives h = 12. The pure 4% target and a 36-month trailing mean both hurt.
- Food has short-run momentum but no medium-run memory.
- A fix stops the newest month from contaminating its own seasonal factor.

**Rejected:** oil pass-through, food level reversal, food follows core.

**Caveat:** if inflation settles near 4%, the higher anchor will hurt at h = 12.

## B2 (data to Dec 2023). Final 0.699 (h1 0.701, h3 0.806, h6 0.670, h12 0.630)
**Model:**
- Food/non-food index path with trimmed-mean seasonals.
- Non-food trend reverts at 0.9 per month toward the historical mean of non-food YoY.
- Food is transient around the forecast non-food path, with an AR(1) re-estimated at each forecast date.
- Brent and FX are not used.

**Discoveries:**
- Exact base effects plus stable seasonals do most of the work.
- Food shocks are transient, and core drives the medium term.
- **The long-run anchor is realised average inflation, not the 4% target.** This moved h = 12 from 0.84 to 0.69.

**Rejected:** two-speed momentum, a rolling 60-month anchor, seasonal shrinkage, a moving seasonal window.
