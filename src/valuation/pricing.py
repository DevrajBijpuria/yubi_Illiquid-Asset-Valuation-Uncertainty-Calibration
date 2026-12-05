"""Risk-free curve, cash-flow matrix and spread-to-price maps.

Cash flows live in a padded (bonds x max_periods) matrix plus a boolean mask, so one
vectorised pass discounts every bond. Column j is the j-th coupon counted back from
maturity (column 0 pays at maturity).
"""
from dataclasses import dataclass

import numpy as np

from valuation.daycount import add_months, year_fraction

FACE = 100.0


def nelson_siegel(t: np.ndarray, params) -> np.ndarray:
    """Continuously compounded zero rate r(t) = b0 + b1*f1(t/tau) + b2*f2(t/tau)."""
    b0, b1, b2, tau = params
    x = np.maximum(np.asarray(t, dtype=float), 1e-8) / tau
    f1 = (1.0 - np.exp(-x)) / x
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))


def fit_nelson_siegel(tenors: np.ndarray, rates: np.ndarray):
    """For a fixed tau the betas are linear least squares, so solve all taus on a grid in one
    batched pass (normal equations, 3x3 each) and keep the tau with the smallest squared error."""
    taus = np.linspace(0.2, 6.0, 581)
    x = tenors[None, :] / taus[:, None]
    f1 = (1.0 - np.exp(-x)) / x
    design = np.stack([np.ones_like(x), f1, f1 - np.exp(-x)], axis=2)  # (taus, tenors, 3)
    xt = design.transpose(0, 2, 1)
    beta = np.linalg.solve(xt @ design, (xt @ rates)[..., None])[..., 0]
    fitted = (design @ beta[..., None])[..., 0]
    sse = np.sum((fitted - rates) ** 2, axis=1)
    best = int(np.argmin(sse))
    return (*beta[best], taus[best])


@dataclass
class CashFlows:
    amounts: np.ndarray  # (n, J) cash flow per 100 face, 0 where masked
    times: np.ndarray    # (n, J) ACT/365F years from settlement
    mask: np.ndarray     # (n, J) True where a cash flow is still to be paid
    accrued: np.ndarray  # (n,) accrued interest per 100 face at settlement


def build_cashflows(terms, settle: np.datetime64) -> CashFlows:
    """Remaining cash flows of fixed-coupon bulleted bonds, schedule generated backward from maturity."""
    maturity = terms["maturity_date"].to_numpy().astype("datetime64[D]")
    issue = terms["issue_date"].to_numpy().astype("datetime64[D]")
    coupon = terms["coupon"].to_numpy(dtype=float)
    is_zero = terms["freq"].to_numpy(dtype=int) == 0
    freq = np.where(is_zero, 1, terms["freq"].to_numpy(dtype=int))  # placeholder schedule, masked below
    day_count = terms["day_count"].to_numpy()
    tenor = 12 // freq

    n_periods = (maturity - settle).astype(int) // 28 // tenor + 2  # safe upper bound on remaining periods
    J = int(n_periods.max())
    j = np.arange(J)[None, :]
    # Reference start of period j is the end of period j+1, so shift J+1 dates once.
    dates = add_months(maturity[:, None], -np.arange(J + 1)[None, :] * tenor[:, None])
    period_end, ref_start = dates[:, :-1], dates[:, 1:]
    accrual_start = np.maximum(ref_start, issue[:, None])  # short first stub starts at issue
    # ACT/ACT (ICMA) reference period of the short first stub: one tenor back from the stub's end,
    # as QuantLib does. Stepping back from maturity instead differs after month-end clamping
    # (maturity 29 Aug: stub ends 28 Feb, reference starts 28 Aug, not 29 Aug).
    stub = ref_start < issue[:, None]
    ref_start = np.where(stub, add_months(period_end, -tenor[:, None]), ref_start)
    mask = (period_end > settle) & (~is_zero[:, None] | (j == 0))  # zero coupon: principal only

    shape = period_end.shape
    yf = year_fraction(accrual_start, period_end, np.broadcast_to(day_count[:, None], shape),
                       ref_start, period_end, np.broadcast_to(freq[:, None], shape))
    amounts = FACE * coupon[:, None] * yf
    amounts[:, 0] += FACE
    amounts = np.where(mask, amounts, 0.0)

    # Accrual period: the unpaid period whose reference start is on or before settlement.
    current = mask & (ref_start <= settle)
    k = np.argmax(current, axis=1)
    rows = np.arange(len(terms))
    start_k = accrual_start[rows, k]
    accrued_yf = year_fraction(start_k, np.full(len(terms), settle), day_count,
                               ref_start[rows, k], period_end[rows, k], freq)
    accrued = np.where(current.any(axis=1), FACE * coupon * accrued_yf, 0.0)  # zero coupon: none

    times = np.where(mask, (period_end - settle).astype(float) / 365.0, 0.0)
    return CashFlows(amounts, times, mask, accrued)


def dirty_price(cf: CashFlows, curve_params, spread: np.ndarray) -> np.ndarray:
    """P(s) = sum CF_i * exp(-(r(t_i) + s) * t_i); spread is a decimal, one per bond."""
    rates = nelson_siegel(cf.times, curve_params)
    discount = np.exp(-(rates + np.asarray(spread, dtype=float)[:, None]) * cf.times)
    return np.sum(cf.amounts * discount, axis=1)


def clean_price(cf: CashFlows, curve_params, spread: np.ndarray) -> np.ndarray:
    return dirty_price(cf, curve_params, spread) - cf.accrued


def risk_free_duration(cf: CashFlows, curve_params) -> np.ndarray:
    """PV-weighted mean time of cash flows on the risk-free curve (spread 0).

    Depends only on the term sheet and the curve, never on trades, so bucketing by it
    cannot leak trade noise into the comparables.
    """
    pv = cf.amounts * np.exp(-nelson_siegel(cf.times, curve_params) * cf.times)
    return np.sum(pv * cf.times, axis=1) / np.sum(pv, axis=1)
