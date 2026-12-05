import numpy as np
import pandas as pd

from valuation.engine import prepare
from valuation.generator import VALUATION_DATE, generate_market
from valuation.matrix import matrix_spread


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
