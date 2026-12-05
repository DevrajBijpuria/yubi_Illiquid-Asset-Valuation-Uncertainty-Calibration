"""Matrix (comparables) baseline spread.

Each bond's own trades are summarised into one observed spread. A bond's matrix spread is the
median observed spread of its comparables (same sector, rating, duration bucket), excluding the
bond itself, so its own trade noise never enters its own baseline. A bond with no traded
comparables falls back to the rating curve: same rating and duration bucket across all sectors.
"""
import numpy as np
import pandas as pd

DURATION_EDGES = np.array([2.0, 5.0, 10.0])  # years; buckets [0,2) [2,5) [5,10) [10,inf)
LIQUIDITY_BUCKETS = ("liquid", "medium", "illiquid")
NO_TRADE_DAYS = 999  # days-since-last-trade for a bond with no trade in the tape
LAST_N_TRADES = 3
MAD_TO_SIGMA = 1.4826


def bond_observations(bond_ids: pd.Series, trades: pd.DataFrame, valuation_date) -> pd.DataFrame:
    """Per bond: median spread of its last 3 trades, days since its last trade, trade count."""
    t = trades.sort_values(["bond_id", "trade_date"], kind="stable")
    last = t.groupby("bond_id").tail(LAST_N_TRADES).groupby("bond_id")
    obs = pd.DataFrame({
        "obs_spread": last["spread_bp"].median(),
        "last_trade": last["trade_date"].max(),
        "n_trades": t.groupby("bond_id").size(),
    }).reindex(bond_ids)
    days = (np.datetime64(valuation_date, "D") - obs["last_trade"].to_numpy().astype("datetime64[D]"))
    obs["days_since_trade"] = np.where(obs["last_trade"].isna(), NO_TRADE_DAYS, days.astype("int64"))
    obs["n_trades"] = obs["n_trades"].fillna(0).astype(int)
    return obs.drop(columns="last_trade").reset_index(drop=True)


def liquidity_bucket(days_since_trade: np.ndarray) -> np.ndarray:
    return np.select([days_since_trade <= 7, days_since_trade <= 60], ["liquid", "medium"], "illiquid")


def duration_bucket(duration: np.ndarray) -> np.ndarray:
    return np.searchsorted(DURATION_EDGES, duration, side="right")


def _row_nanmedian(values: np.ndarray) -> np.ndarray:
    """Median of each row ignoring NaN (rows need at least one value). np.sort puts NaN last, so
    the median sits at the middle of the first `count` entries. Much faster than np.nanmedian."""
    srt = np.sort(values, axis=1)
    count = np.sum(~np.isnan(values), axis=1)
    rows = np.arange(len(values))
    return 0.5 * (srt[rows, (count - 1) // 2] + srt[rows, count // 2])


def matrix_spread(sector, rating, dur_bucket, obs_spread):
    """Returns (matrix spread bp, comparables' robust dispersion bp, comparable count)."""
    n = len(obs_spread)
    obs = np.asarray(obs_spread, dtype=float)
    spread, dispersion, count = np.full(n, np.nan), np.zeros(n), np.zeros(n, dtype=int)

    groups = pd.DataFrame({"s": sector, "r": rating, "d": dur_bucket}).groupby(["s", "r", "d"]).indices
    for idx in groups.values():
        values = np.tile(obs[idx], (len(idx), 1))
        np.fill_diagonal(values, np.nan)  # leave the bond itself out
        count[idx] = np.sum(~np.isnan(values), axis=1)
        has = count[idx] > 0
        rows = values[has]
        med = _row_nanmedian(rows)
        spread[idx[has]] = med
        dispersion[idx[has]] = MAD_TO_SIGMA * _row_nanmedian(np.abs(rows - med[:, None]))

    # Fallback for bonds with no traded comparable: rating curve at the same duration bucket,
    # then the whole rating, then the whole market (the last two only matter for tiny inputs).
    keys = pd.DataFrame({"r": rating, "d": dur_bucket, "all": 0})
    for level in (["r", "d"], ["r"], ["all"]):
        group = keys.groupby(level).ngroup().to_numpy()
        for i in np.flatnonzero(np.isnan(spread)):
            pool = np.flatnonzero((group == group[i]) & ~np.isnan(obs))
            vals = obs[pool[pool != i]]
            if len(vals):
                spread[i] = np.median(vals)
                dispersion[i] = MAD_TO_SIGMA * np.median(np.abs(vals - spread[i]))
    return spread, dispersion, count
