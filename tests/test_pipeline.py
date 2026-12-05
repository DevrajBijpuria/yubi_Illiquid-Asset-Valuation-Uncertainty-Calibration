"""End to end through the CSV boundary: determinism, finiteness, stress input."""
import numpy as np
import pandas as pd
import pytest

from valuation.__main__ import run
from valuation.generator import generate_market, read_market, write_market


def test_same_seed_gives_bit_identical_valuations(tmp_path):
    for name in ("a", "b"):
        write_market(generate_market(42, n_bonds=800), tmp_path / name / "data")
        run(tmp_path / name / "data", tmp_path / name / "out", review_tol=2.0)
    first = (tmp_path / "a" / "out" / "valuations.csv").read_bytes()
    assert first == (tmp_path / "b" / "out" / "valuations.csv").read_bytes()
    report = (tmp_path / "a" / "out" / "report.html").read_text(encoding="utf-8")
    assert report.count("<svg") == 3 and "Calibration curve" in report and "nan" not in report


def test_regime_shock_market_runs_clean(tmp_path):
    write_market(generate_market(77, n_bonds=1500, shock=True), tmp_path / "data")
    run(tmp_path / "data", tmp_path / "out", review_tol=2.0)
    v = pd.read_csv(tmp_path / "out" / "valuations.csv")
    numeric = v.select_dtypes("number").to_numpy()
    assert np.isfinite(numeric).all()
    assert not v.isna().any().any()
    assert (v["price_lo95"] <= v["clean_price"]).all() and (v["clean_price"] <= v["price_hi95"]).all()


def test_bad_input_is_rejected(tmp_path):
    m = generate_market(1, n_bonds=50)
    m.terms.loc[3, "rating"] = "CCC-"
    write_market(m, tmp_path)
    with pytest.raises(ValueError, match="unknown ratings"):
        read_market(tmp_path)


def test_empty_trade_tape_is_rejected(tmp_path):
    m = generate_market(1, n_bonds=50)
    m.trades = m.trades.iloc[:0]
    write_market(m, tmp_path)
    with pytest.raises(ValueError, match="no trade"):
        read_market(tmp_path)
