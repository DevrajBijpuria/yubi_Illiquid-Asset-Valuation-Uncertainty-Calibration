import numpy as np
import pandas as pd

from valuation.engine import prepare
from valuation.generator import VALUATION_DATE, generate_market
from valuation.matrix import matrix_spread, roll_forward, sector_index


def test_matrix_is_robust_median_of_comparables_excluding_self():
    sector = np.array(["FIN"] * 5)
    rating = np.array(["A"] * 5)
    bucket = np.zeros(5, dtype=int)
    obs = np.array([100.0, 110.0, 120.0, 130.0, np.nan])
    s, disp, n = matrix_spread(sector, rating, bucket, obs)
    np.testing.assert_allclose(s, [120.0, 120.0, 110.0, 110.0, 115.0])
    np.testing.assert_array_equal(n, [3, 3, 3, 3, 4])
    assert (disp > 0).all()


def test_bond_with_zero_comparables_falls_back_to_rating_curve():
    sector = np.array(["FIN", "FIN", "IND", "TECH"])
    rating = np.array(["A", "A", "A", "A"])
    bucket = np.array([1, 1, 1, 3])
    obs = np.array([100.0, 104.0, 108.0, np.nan])
    s, _, n = matrix_spread(sector, rating, bucket, obs)
    assert n[2] == 0 and s[2] == 102.0  # IND has no other bond: median of FIN/A/bucket-1 peers
    assert n[3] == 0 and s[3] == 104.0  # nothing at bucket 3 either: whole A rating curve
    assert np.isfinite(s).all()


def test_single_outlier_trade_barely_moves_comparables():
    m = generate_market(2, n_bonds=2000)
    base = prepare(m).frame
    # A fat-finger trade at +2000bp on one traded bond, printed on the valuation date.
    victim = base.loc[(base["days_since_trade"] < 999) & (base["comp_count"] >= 8), "bond_id"].iloc[0]
    bad = pd.DataFrame({"bond_id": [victim], "trade_date": [VALUATION_DATE], "size_mm": [0.01],
                        "spread_bp": [2000.0]})
    m.trades = pd.concat([m.trades, bad], ignore_index=True)
    hit = prepare(m).frame
    peers = (base["sector"] == base.loc[base.bond_id == victim, "sector"].iloc[0]) & \
            (base["rating"] == base.loc[base.bond_id == victim, "rating"].iloc[0]) & (base.bond_id != victim)
    moved = (hit.loc[peers, "matrix_spread"] - base.loc[peers, "matrix_spread"]).abs()
    level = base.loc[peers, "matrix_spread"].abs()
    assert (moved <= 0.25 * level).all()     # a median moves at most one order statistic
    assert moved.max() < 2000.0 * 0.05       # nowhere near a mean's response


def test_matrix_spread_tracks_truth():
    f = prepare(generate_market(4)).frame
    f = f[~f["defaulted"]]
    err = (f["matrix_spread"] - f["true_spread_bp"]).abs()
    naive = (f.groupby("rating")["true_spread_bp"].transform("median") - f["true_spread_bp"]).abs()
    assert err.median() < 40.0
    assert np.isfinite(f["matrix_spread"]).all()
    assert err.mean() < 1.5 * naive.mean()


def test_index_is_flat_in_a_calm_market():
    """No invented trend. One market's index wanders by estimation noise (measured sd about 1% of
    spread for quotes older than 200 days), so the bias check averages ten markets; each single
    market must still stay within 5%."""
    medians = []
    for seed in range(10):
        m = generate_market(seed)
        adjusted = roll_forward(m.trades, m.terms, VALUATION_DATE)  # same row order as m.trades
        shift = adjusted["spread_bp"].to_numpy() - m.trades["spread_bp"].to_numpy()
        truth = m.trades[["bond_id"]].merge(m.truth, on="bond_id")["true_spread_bp"].to_numpy()
        age = (VALUATION_DATE - m.trades["trade_date"].to_numpy().astype("datetime64[D]")).astype(int)
        medians.append([np.median(shift[w] / truth[w]) for w in (age < 30, age > 200)])
    medians = np.array(medians)
    assert np.abs(medians).max() < 0.05
    assert np.abs(medians.mean(axis=0)).max() < 0.01


def test_index_lifts_stale_trades_after_a_shock():
    m = generate_market(3, shock=True)
    adjusted = roll_forward(m.trades, m.terms, VALUATION_DATE)
    t = adjusted.merge(m.trades[["bond_id", "trade_date", "size_mm"]].assign(raw=m.trades["spread_bp"]),
                       on=["bond_id", "trade_date", "size_mm"]).merge(m.truth, on="bond_id")
    age = (VALUATION_DATE - t["trade_date"].to_numpy().astype("datetime64[D]")).astype(int)
    stale = age > 30  # quoted before the widening
    raw_bias = np.median((t["raw"] - t["true_spread_bp"])[stale] / t["true_spread_bp"][stale])
    adj_bias = np.median((t["spread_bp"] - t["true_spread_bp"])[stale] / t["true_spread_bp"][stale])
    assert raw_bias < -0.2            # stale quotes sit well below today's level
    assert abs(adj_bias) < 0.25 * abs(raw_bias)


def test_index_recovers_a_known_jump():
    rng = np.random.default_rng(0)
    n_bonds, n_days = 400, 120
    bond = np.repeat(np.arange(n_bonds), 12)
    day = rng.integers(0, n_days, len(bond))
    true_index = np.where(np.arange(n_days) < 80, -0.3, 0.0)  # spreads widen by 0.3 x level on day 80
    rel = rng.uniform(0.8, 1.2, n_bonds)[bond] + true_index[day] + rng.normal(0, 0.03, len(bond))
    est = sector_index(day, bond, rel, n_days)
    # The smoothness penalty is a ridge prior: it trades a little jump size for less noise
    # (measured 0.278 of 0.300 here), so allow 10% shrinkage, but no trend on either side.
    assert abs(est[:70].mean() - (-0.3)) < 0.03
    assert np.ptp(est[:70]) < 0.02 and np.ptp(est[90:]) < 0.02
    assert abs(est[90:].mean()) < 0.02
