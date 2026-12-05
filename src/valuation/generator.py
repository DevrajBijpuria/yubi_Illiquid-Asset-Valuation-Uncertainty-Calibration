"""Seeded synthetic bond market with known ground truth.

Every random draw comes from one numpy Generator seeded by `seed`, so the same
seed reproduces the market bit for bit and a different seed gives a different
curve, spread surface, bond universe and trade tape.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from valuation.pricing import nelson_siegel

VALUATION_DATE = np.datetime64("2026-06-30")
SECTORS = np.array(["FIN", "IND", "UTIL", "TECH", "ENERGY", "TELECOM"])
RATINGS = np.array(["AAA", "AA", "A", "BBB", "BB", "B"])
DAY_COUNTS = np.array(["30/360", "ACT/365F", "ACT/ACT"])
CURVE_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30], dtype=float)
SHOCK_LEAD_DAYS = 20  # shock happens this many days before the valuation date


@dataclass
class Market:
    terms: pd.DataFrame   # one row per bond: the term sheet
    trades: pd.DataFrame  # trade tape: bond_id, trade_date, size_mm, spread_bp
    curve: pd.DataFrame   # risk-free zero rates at standard tenors, as of valuation_date
    truth: pd.DataFrame   # bond_id, true_spread_bp (fair spread at valuation date)


def generate_market(seed: int, n_bonds: int = 5000, n_days: int = 250, shock: bool = False) -> Market:
    rng = np.random.default_rng(seed)

    # Risk-free curve: Nelson-Siegel with seed-dependent level, slope, curvature, decay.
    ns = (rng.uniform(0.02, 0.07), rng.uniform(-0.03, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(0.8, 3.0))

    # Spread surface: rating level x market factor, sector offset, maturity term structure.
    rating_level = np.array([40.0, 60.0, 90.0, 150.0, 300.0, 500.0]) * rng.uniform(0.7, 1.4)
    sector_offset = rng.normal(0.0, 25.0, len(SECTORS))

    sector = rng.integers(0, len(SECTORS), n_bonds)
    rating = rng.choice(len(RATINGS), n_bonds, p=[0.05, 0.12, 0.28, 0.30, 0.15, 0.10])
    tenor_years = rng.choice([2, 3, 5, 7, 10, 15, 20, 30], n_bonds, p=[0.1, 0.12, 0.25, 0.15, 0.2, 0.06, 0.06, 0.06])
    age_days = (rng.uniform(0.0, 1.0, n_bonds) * tenor_years * 365.25).astype(int)
    issue = VALUATION_DATE - age_days
    maturity = _add_years(issue, tenor_years)
    too_short = maturity <= VALUATION_DATE + 7
    maturity[too_short] = VALUATION_DATE + 7 + rng.integers(1, 120, too_short.sum())
    remaining_years = (maturity - VALUATION_DATE).astype(float) / 365.0

    term_factor = 0.7 + 0.3 * np.log1p(remaining_years) / np.log(11.0)
    level = np.maximum(rating_level[rating] * term_factor + sector_offset[sector], 5.0)
    idio = rng.normal(0.0, 0.2 * level)
    true_spread = np.maximum(level + idio, 1.0)

    freq = rng.choice([0, 1, 2], n_bonds, p=[0.05, 0.30, 0.65])
    par_rate = nelson_siegel(np.maximum(tenor_years, 0.25).astype(float), ns) + level / 1e4
    coupon = np.where(freq == 0, 0.0, np.round(np.maximum(par_rate, 0.0) * 800) / 800)
    issue_size_mm = np.round(np.exp(rng.normal(np.log(500.0), 0.8, n_bonds)), 1)
    defaulted = rng.uniform(size=n_bonds) < 0.005

    terms = pd.DataFrame({
        "bond_id": [f"B{seed:03d}-{i:05d}" for i in range(n_bonds)],
        "sector": SECTORS[sector],
        "rating": RATINGS[rating],
        "coupon": coupon,
        "freq": freq,
        "day_count": rng.choice(DAY_COUNTS, n_bonds, p=[0.4, 0.3, 0.3]),
        "issue_date": issue,
        "maturity_date": maturity,
        "issue_size_mm": issue_size_mm,
        "defaulted": defaulted,
        "recovery": np.round(rng.uniform(0.2, 0.6, n_bonds), 3),
    })

    # Regime shock: spreads widen SHOCK_LEAD_DAYS before valuation; earlier trades saw the old level.
    pre_shock_spread = true_spread.copy()
    if shock:
        widening = rng.uniform(0.3, 0.6) + rng.normal(0.0, 0.1, len(SECTORS))
        true_spread = true_spread * (1.0 + np.maximum(widening[sector], 0.05))

    trades = _simulate_trades(rng, n_days, issue_size_mm, rating, true_spread, pre_shock_spread, shock)
    trades["bond_id"] = terms["bond_id"].to_numpy()[trades.pop("bond")]
    trades = trades[["bond_id", "trade_date", "size_mm", "spread_bp"]]

    curve = pd.DataFrame({
        "valuation_date": VALUATION_DATE,
        "tenor": CURVE_TENORS,
        "zero_rate": nelson_siegel(CURVE_TENORS, ns),
    })
    truth = pd.DataFrame({"bond_id": terms["bond_id"], "true_spread_bp": true_spread})
    return Market(terms, trades, curve, truth)


def _simulate_trades(rng, n_days, issue_size_mm, rating, true_spread, pre_shock_spread, shock):
    n_bonds = len(rating)
    # Poisson intensity per day: big, investment-grade issues trade often; small high-yield ones rarely.
    log_rate = (np.log(1 / 25) + 0.6 * np.log(issue_size_mm / 500.0)
                - 0.4 * (rating >= 4) + rng.normal(0.0, 1.1, n_bonds))
    counts = rng.poisson(np.exp(log_rate) * n_days)
    bond = np.repeat(np.arange(n_bonds), counts)
    day = rng.integers(0, n_days, len(bond))  # Poisson process conditioned on its count: uniform times
    age = n_days - 1 - day                    # days before valuation date
    size_mm = np.round(np.exp(rng.normal(0.0, 1.2, len(bond))), 3)

    seen = np.where(shock & (age > SHOCK_LEAD_DAYS), pre_shock_spread[bond], true_spread[bond])
    # Noise scale grows with staleness and shrinks with trade size; Student-t(4) tails, unit variance.
    sigma = (3.0 + 0.04 * seen) * np.sqrt(1.0 + age / 20.0) * np.sqrt(1.0 + 0.5 / size_mm)
    noise = sigma * rng.standard_t(4, len(bond)) / np.sqrt(2.0)
    outlier = rng.uniform(size=len(bond)) < 0.005
    noise += outlier * rng.choice([-1.0, 1.0], len(bond)) * rng.uniform(100.0, 300.0, len(bond))

    trades = pd.DataFrame({
        "bond": bond,
        "trade_date": VALUATION_DATE - age,
        "size_mm": size_mm,
        "spread_bp": seen + noise,
    })
    return trades.sort_values(["trade_date", "bond"], kind="stable").reset_index(drop=True)


def _add_years(dates: np.ndarray, years: np.ndarray) -> np.ndarray:
    months = dates.astype("datetime64[M]") + (12 * years).astype("timedelta64[M]")
    day = (dates - dates.astype("datetime64[M]")).astype(int)
    last_day = ((months + 1).astype("datetime64[D]") - months.astype("datetime64[D]")).astype(int) - 1
    return months.astype("datetime64[D]") + np.minimum(day, last_day)


def write_market(market: Market, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    market.terms.to_csv(directory / "terms.csv", index=False)
    market.trades.to_csv(directory / "trades.csv", index=False)
    market.curve.to_csv(directory / "curve.csv", index=False)
    market.truth.to_csv(directory / "truth.csv", index=False)


def read_market(directory: Path) -> Market:
    """Load a market from CSVs. truth.csv is optional (real data has no ground truth)."""
    terms = pd.read_csv(directory / "terms.csv", parse_dates=["issue_date", "maturity_date"])
    trades = pd.read_csv(directory / "trades.csv", parse_dates=["trade_date"])
    curve = pd.read_csv(directory / "curve.csv", parse_dates=["valuation_date"])
    truth_path = directory / "truth.csv"
    truth = pd.read_csv(truth_path) if truth_path.exists() else pd.DataFrame(columns=["bond_id", "true_spread_bp"])
    for col in ("issue_date", "maturity_date"):
        terms[col] = terms[col].to_numpy().astype("datetime64[D]")
    trades["trade_date"] = trades["trade_date"].to_numpy().astype("datetime64[D]")
    curve["valuation_date"] = curve["valuation_date"].to_numpy().astype("datetime64[D]")
    _validate(terms, trades, curve)
    return Market(terms, trades, curve, truth)


def _validate(terms, trades, curve):
    """Input boundary: reject files the engine cannot price instead of producing garbage."""
    need = {"bond_id", "sector", "rating", "coupon", "freq", "day_count", "issue_date",
            "maturity_date", "issue_size_mm", "defaulted", "recovery"}
    if missing := need - set(terms.columns):
        raise ValueError(f"terms.csv missing columns: {sorted(missing)}")
    if missing := {"bond_id", "trade_date", "size_mm", "spread_bp"} - set(trades.columns):
        raise ValueError(f"trades.csv missing columns: {sorted(missing)}")
    if not set(terms["rating"]) <= set(RATINGS):
        raise ValueError(f"unknown ratings: {sorted(set(terms['rating']) - set(RATINGS))}")
    if not set(terms["sector"]) <= set(SECTORS):
        raise ValueError(f"unknown sectors: {sorted(set(terms['sector']) - set(SECTORS))}")
    if not set(terms["day_count"]) <= set(DAY_COUNTS):
        raise ValueError(f"unknown day counts: {sorted(set(terms['day_count']) - set(DAY_COUNTS))}")
    if not set(terms["freq"]) <= {0, 1, 2, 4, 12}:
        raise ValueError("freq must be one of 0 (zero coupon), 1, 2, 4, 12")
    if terms["bond_id"].duplicated().any():
        raise ValueError("duplicate bond_id in terms.csv")
    valuation_date = curve["valuation_date"].iloc[0]
    if (terms["maturity_date"] <= valuation_date).any():
        raise ValueError("terms.csv contains bonds that matured on or before the valuation date")
    if (trades["trade_date"] > valuation_date).any():
        raise ValueError("trades.csv contains trades after the valuation date")
    if not trades["bond_id"].isin(terms.loc[~terms["defaulted"].astype(bool), "bond_id"]).any():
        raise ValueError("trades.csv has no trade in any non-defaulted bond: nothing to build spreads from")
