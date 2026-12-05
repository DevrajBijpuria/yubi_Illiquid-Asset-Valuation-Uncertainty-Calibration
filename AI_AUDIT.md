# AI audit log

Bugs in AI-written code (Claude Opus 5.5) that a test in this repo caught during the build.
Each entry is a real failure from this session, in the order it happened.

## 1. Zero-coupon bonds carried phantom cash flows

- **What the code did:** `build_cashflows` handled `freq = 0` by giving the bond an annual
  placeholder schedule with coupon 0 (comment: "any schedule works"). The price was right,
  because the extra cash flows were 0, but the mask marked every placeholder date as a live
  cash flow: a zero-coupon bond with 3.7 years left reported 4 cash flows instead of 1.
- **Test that exposed it:** `tests/test_pricing.py::test_zero_coupon_bond`
  (`assert cf.mask[0].sum() == 1` failed with 4).
- **Root cause:** the shortcut treated "amount is zero" as equivalent to "no cash flow". The mask
  is the contract the rest of the engine relies on (cash-flow counts, padding width, any
  future per-cash-flow logic), so a value that is numerically harmless still broke it.
- **Fix:** keep the placeholder schedule only to share the vectorised code path, and mask every
  column except maturity for zero-coupon bonds:
  `mask = (period_end > settle) & (~is_zero[:, None] | (j == 0))`.

## 2. Wrong hand-computed expectation in a leave-one-out test (test-side error)

- **What the code did:** the engine was correct; the AI-written test was not. In
  `test_matrix_is_robust_median_of_comparables_excluding_self` the expected matrix spread for the
  bond observed at 120 bp was written as 115 bp, the median of all four peers including itself.
- **What exposed it:** running the test: the engine returned 110 bp (median of 100, 110, 130).
- **Root cause:** the expectation was computed without leaving the bond out, which is exactly the
  property the test was meant to check. A test written in the same breath as the code can encode
  the same misunderstanding the code is supposed to avoid.
- **Fix:** corrected the expectation to 110 bp after recomputing each row by hand.

## 3. Residual model blind to the market's spread level (found by a seed sweep, not a unit test)

- **What the code did:** the first LightGBM residual model used the eight features listed in
  SUBMISSION.md plus `own_gap` (the bond's own last observed spread minus its matrix spread). It
  predicted residual quantiles in absolute basis points, with no input that says how wide spreads
  are in this market overall.
- **What exposed it:** `tests/test_conformal.py::test_held_out_coverage_per_liquidity_bucket`
  **passed**, because it pools seeds 7 to 9. A 40-seed sweep of single unseen markets showed the
  problem: mean 90% coverage was right (0.902), but a single market ranged from 0.867 to 0.939, a
  standard deviation of 0.019, two to three times what independent bonds would give.
- **Root cause:** the generator scales idiosyncratic spread noise with the spread level
  (sigma = 0.2 x level), and the level of a whole market moves by a seeded factor between 0.7 and
  1.4. A model that does not see the level under-covers wide markets and over-covers tight ones.
  The marginal guarantee still held on average over markets, which is why the pooled test passed.
- **Fix:** add the matrix spread itself as a feature, so the quantile width can scale with the
  level. The same sweep on seeds 20 to 59 (none used in training, calibration or tests) gave a
  standard deviation of 0.009, worst market 0.879.
- **Still open:** illiquid coverage averages 0.893 across markets. Calibration uses two markets
  (seeds 5 and 6), and the guarantee averages over the calibration draw too; with two markets the
  market-level component of the calibration scores is not averaged out.

## 4. Adaptive updating was fed the true spread, and the batch run broke under a shock

- **What the code did:** the regime-shock benchmark ran adaptive conformal updating with the
  *true* fair spread as its feedback signal, which no production system ever observes. The batch
  pipeline (`make run SHOCK=1`) used only static intervals, so its own report showed about 0.45
  coverage on a shocked market.
- **What exposed it:** checking the build against the assignment PDF's stress requirement. Six
  stress configurations on unseen seeds 101 to 103 held 0.86 to 0.91 coverage, except the shock
  at 0.445. Feeding adaptive updating from the market's own recent prints instead lifted it only
  to about 0.70: intervals cannot widen past the largest calibration score, and the shock's bias
  is bigger than that.
- **Root cause:** a bias problem was being treated as a variance problem. Stale quotes from before
  the widening understate today's spread, and no interval width fixes a biased centre.
- **Fix:** (a) `matrix.roll_forward`: a per-sector repeat-sales index, estimated from bonds that
  traded more than once, moves every quote to the valuation date before anything else uses it;
  (b) `engine.adapted_alphas`: adaptive updating now replays the input's last 10 days of prints
  (each day valued only from earlier trades) and targets the miss rate those noisy prints show in
  calm calibration markets. Neither step sees a true spread. Shocked seeds 7 to 9 now give 0.875
  coverage (`make bench`); calm coverage is unchanged at 0.900.

## 5. ACT/ACT accrued interest off by one day's worth in a short first coupon (QuantLib parity)

- **What the code did:** for the short first coupon period, `build_cashflows` took the ICMA
  reference period as one schedule step back from maturity. For a bond maturing 29 August, the
  first coupon falls on 28 February, and stepping back from maturity gives 29 August as the
  reference start. QuantLib steps back six months from the first coupon date and gets 28 August.
  Accrued interest differed by 0.000186 per 100 face, far above the 1e-10 tolerance.
- **What exposed it:** `test_accrued_and_cashflows_match_quantlib` failed once inside the Linux
  test image and passed on the rerun: hypothesis draws new random cases each run and happened to
  hit the case (issue 1 Nov 2012, maturity 29 Aug 2042, semiannual, ACT/ACT, settle the next day).
  A brute-force sweep with settlement inside the first period found 14 mismatches in 20,000 bonds
  on the old code and none after the fix. A sweep with settlement uniform over the bond's life
  found none even on the old code, which is why hundreds of earlier runs missed it.
- **Root cause:** two definitions of the notional period agree except after month-end clamping.
- **Fix:** for the stub, `ref_start = add_months(period_end, -tenor)`. The counterexample is pinned
  with `@example`, settlement now falls inside the first six months half the time, and hypothesis
  runs derandomized (`tests/conftest.py`) so the frozen commit gives the same result on every run.

## 6. Over-tight single-seed tests, and one estimator change made for the wrong reason

- **What happened:** the first version of the index used log spreads. A calm-market test on seed 3
  showed very old quotes lifted by 4% and I blamed bias: logs of noisy small spreads are biased
  low (true in principle), and dividing by each bond's own median is a correlated denominator
  (also true). I changed the estimator twice. The deviation on seed 3 stayed near 3%.
- **What settled it:** a ten-seed check. The shift on quotes older than 200 days averaged +0.25%
  with a standard deviation of 1.1%: estimation noise, not bias. Seed 3 was a 2.6-sigma draw. My
  test threshold (2% on one seed) was the error.
- **Similarly:** the known-jump test expected the index to recover a 0.30 jump within 0.02. The
  smoothness penalty is a ridge prior and shrinks jumps (0.278 measured), so the expectation, not
  the code, was wrong.
- **What stayed:** the difference-based estimator, the sector-and-rating denominator and the
  two-pass weighting are all sound and kept. The calm test now averages ten seeds; the jump test
  allows the documented shrinkage. Lesson: check whether a failure is signal or noise before
  changing code.
