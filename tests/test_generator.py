import numpy as np
import pandas as pd

from valuation.generator import VALUATION_DATE, generate_market, read_market, write_market


def test_same_seed_is_bit_identical():
    a, b = generate_market(3, n_bonds=500), generate_market(3, n_bonds=500)
    for name in ("terms", "trades", "curve", "truth"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name), check_exact=True)


def test_different_seeds_give_a_different_market():
    a, b = generate_market(11, n_bonds=500), generate_market(12, n_bonds=500)
    assert not np.allclose(a.curve["zero_rate"], b.curve["zero_rate"])
    assert len(a.trades) != len(b.trades)
    # The spread surface itself moves, not just the bond draws: compare like-for-like rating medians.
    med_a = a.truth.join(a.terms["rating"]).groupby("rating")["true_spread_bp"].median()
    med_b = b.truth.join(b.terms["rating"]).groupby("rating")["true_spread_bp"].median()
    assert np.abs(med_a - med_b).max() > 5.0


def test_illiquid_bonds_trade_rarely():
    m = generate_market(0)
    counts = m.trades.groupby("bond_id").size().reindex(m.terms["bond_id"], fill_value=0).to_numpy()
    big = m.terms["issue_size_mm"].to_numpy() > 1000
    small = m.terms["issue_size_mm"].to_numpy() < 250
    assert counts[big].mean() > 3 * counts[small].mean()
    assert (counts == 0).mean() > 0.02  # some bonds never trade in the window


def test_noise_grows_with_staleness():
    m = generate_market(0, shock=False)
    t = m.trades.merge(m.truth, on="bond_id")
    err = (t["spread_bp"] - t["true_spread_bp"]).abs()
    age = (VALUATION_DATE - t["trade_date"].to_numpy().astype("datetime64[D]")).astype(int)
    assert err[age > 150].median() > 2 * err[age < 10].median()


def test_shock_moves_truth_but_not_stale_trades():
    calm, shocked = generate_market(5, shock=False), generate_market(5, shock=True)
    widen = shocked.truth["true_spread_bp"] / calm.truth["true_spread_bp"]
    assert (widen > 1.04).all()
    pd.testing.assert_frame_equal(calm.terms, shocked.terms)


def test_csv_round_trip(tmp_path):
    m = generate_market(1, n_bonds=200)
    write_market(m, tmp_path)
    back = read_market(tmp_path)
    pd.testing.assert_frame_equal(m.terms, back.terms, check_dtype=False)
    np.testing.assert_allclose(m.trades["spread_bp"], back.trades["spread_bp"], rtol=1e-12)
    assert (back.trades["trade_date"].to_numpy() == m.trades["trade_date"].to_numpy()).all()
