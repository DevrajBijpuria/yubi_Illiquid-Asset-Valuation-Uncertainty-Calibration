"""Cash-flow engine: QuantLib parity (test-only oracle), monotonicity and edge cases."""
import datetime as dt

import numpy as np
import pandas as pd
import QuantLib as ql
from hypothesis import example, given, settings
from hypothesis import strategies as st

from valuation.daycount import act_365f, thirty_360
from valuation.pricing import (build_cashflows, clean_price, dirty_price, fit_nelson_siegel,
                               nelson_siegel)

TOL = 1e-10
dates = st.dates(min_value=dt.date(2000, 1, 1), max_value=dt.date(2060, 12, 31))


def qd(d) -> ql.Date:
    d = pd.Timestamp(d)
    return ql.Date(d.day, d.month, d.year)


def np_date(d) -> np.ndarray:
    return np.array([np.datetime64(d, "D")])


QL_DAYCOUNT = {
    "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
    "ACT/365F": ql.Actual365Fixed(),
    "ACT/ACT": ql.ActualActual(ql.ActualActual.ISMA),
}


def one_bond(issue, maturity, coupon, freq, day_count):
    return pd.DataFrame({
        "issue_date": [np.datetime64(issue, "D")], "maturity_date": [np.datetime64(maturity, "D")],
        "coupon": [coupon], "freq": [freq], "day_count": [day_count],
    })


def ql_bond(issue, maturity, coupon, freq, day_count):
    tenor = ql.Period(12 // freq, ql.Months)
    schedule = ql.Schedule(qd(issue), qd(maturity), tenor, ql.NullCalendar(), ql.Unadjusted,
                           ql.Unadjusted, ql.DateGeneration.Backward, False)
    return ql.FixedRateBond(0, 100.0, schedule, [coupon], QL_DAYCOUNT[day_count])


@given(dates, dates)
def test_thirty_360_matches_quantlib(a, b):
    ours = thirty_360(np_date(a), np_date(b))[0]
    assert abs(ours - QL_DAYCOUNT["30/360"].yearFraction(qd(a), qd(b))) < TOL


@given(dates, dates)
def test_act_365f_matches_quantlib(a, b):
    ours = act_365f(np_date(a), np_date(b))[0]
    assert abs(ours - QL_DAYCOUNT["ACT/365F"].yearFraction(qd(a), qd(b))) < TOL


bond_cases = st.tuples(
    st.dates(min_value=dt.date(2005, 1, 1), max_value=dt.date(2030, 12, 31)),  # issue
    st.integers(min_value=40, max_value=30 * 365),                               # life in days
    st.floats(min_value=0.0, max_value=0.15),                                    # coupon
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(["30/360", "ACT/365F", "ACT/ACT"]),
    st.floats(min_value=0.0, max_value=1.0),                                     # settle position
    st.booleans(),  # settle inside the first ~6 months, where the short first stub lives
)


def case_dates(case):
    issue, life, coupon, freq, day_count, pos, early = case
    span = min(life - 2, 180) if early else life - 2
    return (issue, issue + dt.timedelta(days=life), issue + dt.timedelta(days=1 + int(pos * span)),
            coupon, freq, day_count)


@settings(max_examples=300, deadline=None)
@given(bond_cases)
# Found by hypothesis in the Linux image: ACT/ACT stub whose reference period crosses a month-end clamp.
@example(case=(dt.date(2012, 11, 1), 10893, 0.125, 2, "ACT/ACT", 0.0, False))
def test_accrued_and_cashflows_match_quantlib(case):
    issue, maturity, settle, coupon, freq, day_count = case_dates(case)
    cf = build_cashflows(one_bond(issue, maturity, coupon, freq, day_count), np.datetime64(settle, "D"))
    bond = ql_bond(issue, maturity, coupon, freq, day_count)

    assert abs(cf.accrued[0] - bond.accruedAmount(qd(settle))) < TOL

    ql_flows = {}
    for c in bond.cashflows():
        if c.date() > qd(settle):
            ql_flows[c.date().serialNumber()] = ql_flows.get(c.date().serialNumber(), 0.0) + c.amount()
    ours = cf.amounts[0][cf.mask[0]]
    assert len(ours) == len(ql_flows)
    np.testing.assert_allclose(np.sort(ours), np.sort(list(ql_flows.values())), rtol=0, atol=TOL)


@settings(max_examples=100, deadline=None)
@given(bond_cases, st.floats(min_value=-0.02, max_value=0.15))
def test_dirty_price_matches_quantlib_flat_continuous(case, y):
    issue, maturity, settle, coupon, freq, day_count = case_dates(case)
    cf = build_cashflows(one_bond(issue, maturity, coupon, freq, day_count), np.datetime64(settle, "D"))
    ours = dirty_price(cf, (y, 0.0, 0.0, 1.0), np.array([0.0]))[0]
    rate = ql.InterestRate(y, ql.Actual365Fixed(), ql.Continuous, ql.Annual)
    theirs = ql.CashFlows.npv(ql_bond(issue, maturity, coupon, freq, day_count).cashflows(),
                              rate, False, qd(settle), qd(settle))
    assert abs(ours - theirs) < 1e-9


@settings(max_examples=200, deadline=None)
@given(bond_cases, st.floats(-0.02, 0.08), st.floats(-0.03, 0.03), st.floats(-0.05, 0.10),
       st.floats(0.0001, 0.05))
def test_price_strictly_decreasing_in_spread(case, b0, b1, s, ds):
    issue, maturity, settle, coupon, freq, day_count = case_dates(case)
    cf = build_cashflows(one_bond(issue, maturity, coupon, freq, day_count), np.datetime64(settle, "D"))
    curve = (b0, b1, 0.0, 1.5)
    p_lo, p_hi = dirty_price(cf, curve, np.array([s + ds]))[0], dirty_price(cf, curve, np.array([s]))[0]
    assert np.isfinite(p_lo) and np.isfinite(p_hi)
    assert p_lo < p_hi


def test_zero_coupon_bond():
    cf = build_cashflows(one_bond("2020-03-15", "2030-03-15", 0.0, 0, "ACT/ACT"), np.datetime64("2026-06-30"))
    t = (np.datetime64("2030-03-15") - np.datetime64("2026-06-30")).astype(float) / 365.0
    assert cf.accrued[0] == 0.0 and not np.signbit(cf.accrued[0])  # +0.0, not -0.0
    assert cf.mask[0].sum() == 1
    assert abs(dirty_price(cf, (0.04, 0, 0, 1), np.array([0.01]))[0] - 100 * np.exp(-0.05 * t)) < 1e-12


def test_less_than_one_coupon_period_left():
    cf = build_cashflows(one_bond("2021-08-15", "2026-08-15", 0.06, 2, "30/360"), np.datetime64("2026-06-30"))
    assert cf.mask[0].sum() == 1
    assert abs(cf.amounts[0][cf.mask[0]][0] - 103.0) < 1e-12
    assert abs(cf.accrued[0] - 100 * 0.06 * 135 / 360) < 1e-12  # 15 Feb -> 30 Jun is 135 days in 30/360


def test_settlement_exactly_on_coupon_date():
    for dc in ("30/360", "ACT/365F", "ACT/ACT"):
        cf = build_cashflows(one_bond("2020-06-30", "2030-06-30", 0.05, 2, dc), np.datetime64("2026-06-30"))
        assert cf.accrued[0] == 0.0
        assert cf.mask[0].sum() == 8  # the coupon paid today belongs to the seller
        assert cf.times[0][cf.mask[0]].min() > 0


def test_negative_yields_price_above_par_and_finite():
    cf = build_cashflows(one_bond("2024-01-10", "2031-01-10", 0.0, 0, "ACT/365F"), np.datetime64("2026-06-30"))
    p = dirty_price(cf, (-0.01, -0.005, 0.0, 2.0), np.array([0.0]))[0]
    assert np.isfinite(p) and p > 100.0
    assert clean_price(cf, (-0.01, -0.005, 0.0, 2.0), np.array([0.0]))[0] == p


def test_nelson_siegel_fit_recovers_curve():
    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30.0])
    true = (0.045, -0.02, 0.01, 1.7)
    fitted = fit_nelson_siegel(tenors, nelson_siegel(tenors, true))
    grid = np.linspace(0.1, 30, 300)
    assert np.max(np.abs(nelson_siegel(grid, fitted) - nelson_siegel(grid, true))) < 1e-6
