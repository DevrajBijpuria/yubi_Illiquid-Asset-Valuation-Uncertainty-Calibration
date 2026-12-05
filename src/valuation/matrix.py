"""Matrix (comparables) baseline spread.

Trades are first rolled forward to the valuation date with a per-sector repeat-sales index, so a
stale quote reflects today's market level. Each bond's own trades are then summarised into one
observed spread. A bond's matrix spread is the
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
# Penalty on day-to-day index changes. Picked from {20, 200} on seeds 101-103 (200 was less noisy on
# 500-bond markets); never tuned on the benchmark test seeds 7-9.
INDEX_SMOOTHING = 200.0


def sector_index(day, bond, rel_spread, n_days, smooth=INDEX_SMOOTHING):
    """Repeat-sales spread index for one sector, one value per day, I[last day] = 0.

    `rel_spread` is each trade's spread divided by a fixed reference level (see roll_forward). Two consecutive trades
    of the same bond satisfy r2 - r1 = I[d2] - I[d1] + noise, so the bond's own level cancels and
    only the market move remains. Weighted least squares over all such pairs plus
    smooth * sum (I[d] - I[d-1])^2. Two passes: the first is unweighted; its residuals give a
    robust noise scale for each age band of the pair's older trade (stale quotes are noisier),
    and the second weights each pair by 1 / scale^2 and drops pairs beyond 5 scales (fat-finger
    trades). With no pairs the index is flat 0. The penalty acts as a ridge prior: it shrinks a
    sudden jump slightly (about 7% in tests/test_matrix.py) in exchange for less noise in thin data.

    Differences, not logs: quote noise is additive and grows with staleness, and the log of a noisy
    spread is biased low (Jensen), which would invent a trend in a calm market.
    """
    order = np.lexsort((day, bond))
    day, bond, rel_spread = day[order], bond[order], rel_spread[order]
    same = bond[1:] == bond[:-1]
    d1, d2, delta = day[:-1][same], day[1:][same], (rel_spread[1:] - rel_spread[:-1])[same]
    weight = np.ones(len(delta))
    keep = np.ones(len(delta), dtype=bool)
    k = np.arange(n_days - 1)
    for _ in range(2):
        a, b, y, w = d1[keep], d2[keep], delta[keep], weight[keep]
        lhs, rhs = np.zeros((n_days, n_days)), np.zeros(n_days)  # normal equations
        np.add.at(lhs, (a, a), w)
        np.add.at(lhs, (b, b), w)
        np.add.at(lhs, (a, b), -w)
        np.add.at(lhs, (b, a), -w)
        np.add.at(rhs, b, w * y)
        np.add.at(rhs, a, -w * y)
        lhs[k, k] += smooth
        lhs[k + 1, k + 1] += smooth
        lhs[k, k + 1] -= smooth
        lhs[k + 1, k] -= smooth
        lhs[-1], rhs[-1] = 0.0, 0.0  # replace the last equation by the anchor I[last] = 0
        lhs[-1, -1] = 1.0
        index = np.linalg.solve(lhs, rhs)
        resid = delta - (index[d2] - index[d1])
        overall = MAD_TO_SIGMA * _mad(resid)
        if overall == 0:
            break
        older_age = n_days - 1 - d1
        edges = np.unique(np.quantile(older_age, np.linspace(0, 1, 9)))  # up to 8 age bands
        band = np.digitize(older_age, edges[1:-1])
        scale = np.array([MAD_TO_SIGMA * _mad(resid[band == j]) for j in range(len(edges) - 1)])
        scale = np.maximum(scale, 0.1 * overall)[band]
        weight = 1.0 / scale**2
        weight /= weight.mean()  # keeps `smooth` on the same footing as in the unweighted pass
        keep = np.abs(resid) <= 5 * scale
    return index


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else 0.0


def roll_forward(trades: pd.DataFrame, terms: pd.DataFrame, valuation_date) -> pd.DataFrame:
    """Move every trade's spread to the valuation date with its sector's index:
    s * (1 + I[valuation] - I[trade day]), with I[valuation] = 0. The index is a relative move, so a
    bond's adjustment is proportional to its own spread (widenings hit high-yield harder in bp).

    For estimation, spreads are divided by the median spread of all trades in the bond's sector and
    rating (at least 5 bp): a level built from thousands of trades, not from the pair being
    compared, so it adds no ratio bias.
    A stale quote from before a market-wide widening is lifted by that widening; in a calm market
    the index is flat and quotes barely move.
    The index uses only the trades passed in, so it never sees anything after valuation_date."""
    t = trades.merge(terms[["bond_id", "sector", "rating"]], on="bond_id")
    age = (np.datetime64(valuation_date, "D") - t["trade_date"].to_numpy().astype("datetime64[D]")).astype(int)
    n_days = int(age.max()) + 1 if len(t) else 1
    day = n_days - 1 - age
    bond = pd.factorize(t["bond_id"])[0]
    spread = t["spread_bp"].to_numpy(dtype=float)
    level = np.maximum(t.groupby(["sector", "rating"])["spread_bp"].transform("median").to_numpy(dtype=float), 5.0)
    shift = np.zeros(len(t))
    for sector in np.unique(t["sector"]):
        m = (t["sector"] == sector).to_numpy()
        index = sector_index(day[m], bond[m], spread[m] / level[m], n_days)
        shift[m] = -spread[m] * index[day[m]]  # I[valuation] = 0
    t["spread_bp"] = spread + shift
    return t.drop(columns=["sector", "rating"])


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
