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
