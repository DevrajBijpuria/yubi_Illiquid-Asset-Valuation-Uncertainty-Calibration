"""Vectorised calendar arithmetic and day-count fractions on numpy datetime64[D] arrays.

Conventions match QuantLib: Thirty360(BondBasis), Actual365Fixed, ActualActual(ISMA).
No business-day adjustment: coupon dates are unadjusted, as in a NullCalendar schedule.
"""
import numpy as np


def ymd(dates: np.ndarray):
    months = dates.astype("datetime64[M]")
    year = months.astype("datetime64[Y]").astype(int) + 1970
    month = months.astype(int) % 12 + 1
    day = (dates - months.astype("datetime64[D]")).astype(int) + 1
    return year, month, day


def add_months(dates: np.ndarray, months) -> np.ndarray:
    """Shift by whole months, clamping the day to the target month's length (31 Aug - 6M = 28/29 Feb)."""
    target = dates.astype("datetime64[M]") + np.asarray(months).astype("timedelta64[M]")
    day0 = (dates - dates.astype("datetime64[M]").astype("datetime64[D]")).astype(int)
    month_len = ((target + 1).astype("datetime64[D]") - target.astype("datetime64[D]")).astype(int)
    return target.astype("datetime64[D]") + np.minimum(day0, month_len - 1)


def thirty_360(d1, d2):
    y1, m1, dd1 = ymd(d1)
    y2, m2, dd2 = ymd(d2)
    dd1 = np.where(dd1 == 31, 30, dd1)
    dd2 = np.where((dd2 == 31) & (dd1 >= 30), 30, dd2)
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)) / 360.0


def act_365f(d1, d2):
    return (d2 - d1).astype(float) / 365.0


def act_act_isma(d1, d2, ref_start, ref_end, freq):
    """ICMA rule for d1, d2 inside one reference coupon period: days / (freq * days in period)."""
    return (d2 - d1).astype(float) / (freq * (ref_end - ref_start).astype(float))


def year_fraction(d1, d2, day_count, ref_start, ref_end, freq):
    """Per-element day count; `day_count` is an array of '30/360' | 'ACT/365F' | 'ACT/ACT'.
    Each convention is evaluated only on its own elements."""
    out = np.empty(np.shape(d1))
    m = day_count == "30/360"
    out[m] = thirty_360(d1[m], d2[m])
    m = day_count == "ACT/365F"
    out[m] = act_365f(d1[m], d2[m])
    m = day_count == "ACT/ACT"
    out[m] = act_act_isma(d1[m], d2[m], ref_start[m], ref_end[m], freq[m])
    return out
