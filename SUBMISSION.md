# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Devraj Bijpuria
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11169
**GitHub Repository Link:** https://github.com/DevrajBijpuria/yubi_Illiquid-Asset-Valuation-Uncertainty-Calibration
**Target Commit Hash:** `<TODO>`

## 1. Problem Definition
Most fixed-income instruments trade rarely, so no recent market price exists to mark them. Evaluated-pricing vendors fill the gap with comparable-based prices, but their quality scores measure *how much input data* was used, not *how wrong the price may be*. The task: from sparse, noisy, stale trades, produce a fair value per instrument **plus an interval whose stated coverage holds empirically**, including for the least liquid bonds.

## 2. Solution Approach with Use Case
**Use case:** an analyst must mark 5,000 bonds for end-of-day NAV; most did not trade today.
1. Load term sheets and the trade tape.
2. Engine fits a risk-free curve and sector × rating spread curves from liquid bonds.
3. Each bond gets a matrix (comparables) spread, then an ML correction.
4. Output per bond: price, 90%/95% intervals, data-sufficiency score (0–10), top drivers.
5. Bonds with intervals wider than tolerance are flagged, so the analyst reviews a small subset instead of everything.

**Trade-offs**
- *Seeded synthetic market vs real TRACE data:* real tick data is not freely available; a generator gives known ground truth (coverage becomes measurable), unlimited out-of-sample seeds and stress regimes. Cost: realism depends on the generator.
- *Model spread, not price:* spreads are comparable across coupons/maturities; price math stays exact and deterministic.
- *Split conformal vs Bayesian intervals:* finite-sample, distribution-free coverage guarantee at negligible cost; Bayesian intervals are only as good as the prior.

## 3. User Interface Design
Batch CLI (`make run`) writes `valuations.csv` and `report.html`: per-bond table (price, interval, score, review flag), calibration curve, coverage-by-liquidity-bucket chart. No interactive UI: the consumer is a batch process.

## 4. System Architecture & Technical Approach
`generator → curve builder → cash-flow engine → matrix baseline → GBM residual → conformal calibrator → reporter`

**Formulation.** Dirty price `P(s) = Σ CFᵢ · exp(−(r(tᵢ) + s)·tᵢ)`, `r` a Nelson–Siegel risk-free curve. Observed spread `s_obs = s* + ε`, with noise variance rising with staleness and small trade size. Goal: estimate `ŝ` and a set `C(x)` with `P(s* ∈ C(x)) ≥ 1 − α`.
- **Baseline:** `s_matrix` = robust median spread of comparables (sector, rating, duration bucket).
- **Residual model:** LightGBM quantile regression for `q_lo`, `q_hi` of `s − s_matrix`. Features: rating, sector, duration, coupon, size, days since last trade, comparable dispersion, comparable count.
- **Calibration:** conformalized quantile regression, score `E = max(q_lo − y, y − q_hi)`, quantile at `⌈(n+1)(1−α)⌉/n`, computed **per liquidity bucket** (Mondrian) so illiquid bonds keep coverage; adaptive conformal updates α under drift.
- **Price interval:** since `P` is strictly decreasing in `s`, endpoints map exactly: `[P(s_hi), P(s_lo)]`.

**Primitives.** Columnar NumPy arrays; cash flows as a padded `bonds × max_periods` matrix with mask, giving one vectorised discount pass. LightGBM: fast CPU tabular learner with native quantile loss. QuantLib is used only as a test oracle.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (automated tests)**
- `P` strictly decreasing in spread; `lower ≤ point ≤ upper`; 90% interval ⊆ 95% interval.
- Held-out coverage ≥ `1 − α − tol` in every liquidity bucket, across unseen seeds.
- Accrued interest and day counts (30/360, ACT/365F, ACT/ACT) match QuantLib to 1e-10.
- Same seed → bit-identical output; no NaN/inf anywhere.

**Edge / adversarial cases:** zero-coupon; < 1 period to maturity; settlement on a coupon date; defaulted bond (recovery-based price); negative yields; zero comparables (falls back to rating curve, widest bucket); single outlier trade; regime-shock seed (`hypothesis` property tests).

**Concurrency:** scoring is stateless; the calibrator is fitted once and read-only during scoring.

## 6. Empirical Benchmarks & Performance Metrics
| Metric | Matrix only | + GBM | + Conformal |
|---|---|---|---|
| Spread MAE (bp) | 29.0 | 11.9 | — |
| 90% coverage: liquid / illiquid | — | 0.870 / 0.859 | 0.910 / 0.882 |
| Mean 90% width (bp) | — | 45.8 | 49.1 |
| Coverage after shock (ACI on/off) | — | — | 0.872 / 0.875 |
| Scoring latency p50/p99 (5k bonds) | 251 / 309 ms | 314 / 418 ms | 334 / 393 ms |

**Environment:** Docker `python:3.11-slim`, Ryzen 7 5800HS, 16 threads, 7.8 GiB RAM; 5,000 bonds, 250 days, seeds 0–9 (train 0–4, calibrate 5–6, test 7–9). All numbers produced by `make bench`.

## 7. Trade-Off Analysis & Scalability Limits
- Padded cash-flow matrix: wastes memory on short bonds, buys full vectorisation.
- Hand-written conformal (~60 lines) over a library: auditability over features.
- Guarantee is marginal, not conditional; Mondrian buckets only partly close that gap.

**At 10× (50k bonds, millions of trades):** comparable lookup (group scans), calibration refit and single-process scoring become the bottlenecks. Remediation: precomputed bucket index, sector-partitioned parallel scoring, Polars/Parquet storage, rolling-window incremental calibration.

## 8. AI Assistance Audit Log
**Tools:** Claude Opus 5.5 (design review, code drafting, test generation). `<add others>`

**Flawed output instance:** the AI gave zero-coupon bonds a placeholder annual schedule with zero coupons. Prices were right, but the mask counted 4 live cash flows instead of 1; `test_zero_coupon_bond` failed. Fix: mask every column except maturity. All caught bugs: `AI_AUDIT.md`.
