# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Devraj Bijpuria
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11169
**GitHub Repository Link:** https://github.com/DevrajBijpuria/yubi_Illiquid-Asset-Valuation-Uncertainty-Calibration
**Target Commit Hash:** `5dc01b1d9ea07e528dd6157b5c0108f8b0dbe304`

## 1. Problem Definition
Most bonds trade rarely, so no recent price exists to mark them. Vendor quality scores measure *how much input data* a price used, not *how wrong it may be*. Task: from sparse, noisy, stale trades, produce a fair value per bond **plus an interval whose stated coverage holds empirically**, including for the least liquid bonds.

## 2. Solution Approach with Use Case
**Use case:** an analyst marks 5,000 bonds for end-of-day NAV; most did not trade today.
1. Load term sheets, trade tape, risk-free curve.
2. Roll stale trades forward with a sector spread index.
3. Matrix (comparables) spread, then an ML correction.
4. Output: price, 90%/95% intervals, data-sufficiency score (0–10), top drivers.
5. Intervals wider than tolerance are flagged, so the analyst reviews a subset.

**Trade-offs**
- *Synthetic market vs TRACE:* known ground truth makes coverage measurable, with unlimited unseen seeds and stress regimes; realism depends on the generator.
- *Model spread, not price:* comparable across coupons and maturities; price math stays exact.
- *Split conformal vs Bayesian:* distribution-free finite-sample coverage; Bayesian intervals are only as good as the prior.

## 3. User Interface Design
`make run` writes `valuations.csv` (price, intervals, score, review flag per bond) and `report.html` (calibration curve, coverage by liquidity bucket, drift check). Batch consumer, so no interactive UI.

## 4. System Architecture & Technical Approach
`generator → cash flows → roll-forward → matrix → GBM residual → drift check → conformal → report`

**Formulation.** `P(s) = Σ CFᵢ·exp(−(r(tᵢ)+s)·tᵢ)`, `r` Nelson–Siegel. Observed `s_obs = s* + ε`, noise rising with staleness. Goal: `C(x)` with `P(s* ∈ C(x)) ≥ 1 − α`.
- **Roll-forward:** repeat trades give `r₂ − r₁ = I(d₂) − I(d₁) + ε`, so bond levels cancel; a weighted, smoothed, trimmed least-squares sector index moves each trade to today.
- **Baseline:** leave-one-out median of comparables (sector, rating, duration bucket); rating-curve fallback.
- **Residual:** LightGBM quantiles (5/50/95%) of `s* − s_matrix` on rating, sector, duration, coupon, size, staleness, comparable dispersion and count, own gap, matrix level.
- **Calibration:** CQR score `max(q_lo − y, y − q_hi)`, rank `⌈(n+1)(1−α)⌉`, per liquidity bucket (Mondrian). Adaptive conformal updating replays the last 10 days of prints, never true spreads.
- **Price interval:** `P` decreases in `s`, so `[P(s_hi), P(s_lo)]` is exact.

**Primitives.** NumPy; padded `bonds × periods` cash-flow matrix with mask (one vectorised pass); LightGBM for native quantile loss; QuantLib only as test oracle.

## 5. Invariants, Concurrency & Edge Conditions
- `P` strictly decreasing in spread; `lower ≤ point ≤ upper`; 90% ⊆ 95%.
- Held-out coverage ≥ `1 − α − tol` per bucket (`tol` = 3σ finite-sample).
- Accrued, cash flows, day counts (30/360, ACT/365F, ACT/ACT) match QuantLib to 1e-10.
- Same seed → byte-identical output; no NaN/inf; pinned image and hashes.

**Edge cases:** zero-coupon; < 1 period left; settlement on coupon date; defaulted (recovery price); negative yields; zero comparables; outlier trade; regime shock; malformed input.

**Concurrency:** stateless scoring; calibrator and α fixed per batch.

## 6. Empirical Benchmarks & Performance Metrics
| Metric | Matrix only | + GBM | + Conformal |
|---|---|---|---|
| Spread MAE (bp) | 29.0 | 11.9 | — |
| 90% coverage: liquid / illiquid | — | 0.870 / 0.859 | 0.910 / 0.882 |
| Mean 90% width (bp) | — | 45.8 | 49.1 |
| Coverage after shock (ACI on/off) | — | — | 0.872 / 0.875 |
| Scoring latency p50/p99 (5k bonds) | 251 / 309 ms | 314 / 418 ms | 334 / 393 ms |

**Environment:** Docker `python:3.11-slim`, Ryzen 7 5800HS, 7.8 GiB; 5,000 bonds, 250 days; train seeds 0–4, calibrate 5–6, test 7–9; `make bench`. Cold `make run`: 126 s.

## 7. Trade-Off Analysis & Scalability Limits
- Padded matrix: memory for vectorisation.
- Hand-written conformal (~70 lines): auditability over features.
- Coverage is marginal, not conditional. A shock breaks exchangeability: 0.875, not 0.90.
- Index smoothing trades noise for lag (shrinks jumps ~7%).

**At 10×:** comparable lookup, dense index solve, calibration refit and single-process scoring bottleneck. Remediation: bucket index, banded solver, sector-parallel scoring, Parquet, rolling calibration.

## 8. AI Assistance Audit Log
**Tools:** Claude Opus 5.5 in Claude Code (design, code, tests, benchmarks).

**Flawed output:** the AI gave zero-coupon bonds a placeholder schedule with zero coupons. Prices were right, but the mask counted 4 cash flows instead of 1; `test_zero_coupon_bond` failed. Fix: mask all but maturity. All caught bugs: `AI_AUDIT.md`.
