"""Conformal layer: exact finite-sample rank, interval invariants, held-out coverage, drift."""
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valuation.conformal import (adaptive_alpha, bucket_margin, conformal_quantile, fit_calibrator,
                                 interval)
from valuation.engine import ALPHAS, adapted_alphas, labelled_frame, prepare, score
from valuation.generator import VALUATION_DATE, generate_market
from valuation.matrix import LIQUIDITY_BUCKETS
from valuation.model import predict_quantiles


@given(st.integers(1, 5000), st.sampled_from(["0.01", "0.05", "0.1", "0.2", "0.25", "0.5"]))
def test_conformal_rank_is_exact_ceil_n_plus_1(n, alpha_text):
    scores = np.arange(n, dtype=float)  # the k-th smallest score is k - 1
    alpha = Fraction(alpha_text)
    k = math.ceil((n + 1) * (1 - alpha))  # exact rational arithmetic, no float error
    expected = min(k, n) - 1
    assert conformal_quantile(scores, float(alpha)) == expected


@settings(max_examples=300)
@given(st.lists(st.tuples(st.floats(-500, 500), st.floats(-500, 500), st.floats(-500, 500)),
                min_size=1, max_size=40),
       st.lists(st.floats(-300, 300), min_size=30, max_size=200))
def test_intervals_ordered_and_nested(raw_q, cal_scores):
    q = np.sort(np.array(raw_q), axis=1)
    cal = {"liquid": np.sort(np.array(cal_scores))}
    buckets = np.array(["liquid"] * len(q))
    lo90, hi90 = interval(q, bucket_margin(cal, buckets, 0.10))
    lo95, hi95 = interval(q, bucket_margin(cal, buckets, 0.05))
    assert (lo90 <= q[:, 1]).all() and (q[:, 1] <= hi90).all()
    assert (lo95 <= lo90).all() and (hi90 <= hi95).all()


@pytest.mark.parametrize("alpha", [0.10, 0.05])
def test_held_out_coverage_per_liquidity_bucket(engine, held_out, alpha):
    q = predict_quantiles(engine.models, held_out)
    y = (held_out["true_spread_bp"] - held_out["matrix_spread"]).to_numpy()
    buckets = held_out["liquidity_bucket"].to_numpy()
    lo, hi = interval(q, bucket_margin(engine.calibrator, buckets, alpha))
    covered = (lo <= y) & (y <= hi)
    for b in LIQUIDITY_BUCKETS:
        n_cal, n_test = len(engine.calibrator[b]), int((buckets == b).sum())
        # Coverage given a calibration set is Beta-distributed with variance ~ a(1-a)/n_cal; the
        # test-set mean adds binomial variance a(1-a)/n_test. Allow three standard deviations.
        tol = 3 * math.sqrt(alpha * (1 - alpha) * (1 / n_cal + 1 / n_test))
        cov = covered[buckets == b].mean()
        assert cov >= 1 - alpha - tol, f"{b}: coverage {cov:.3f} < {1 - alpha - tol:.3f}"
        # ...and not trivially wide: split conformal also caps coverage at 1 - a + 1/(n_cal + 1).
        assert cov <= 1 - alpha + 1 / (n_cal + 1) + tol, f"{b}: coverage {cov:.3f} too high"


def test_gbm_beats_matrix_on_unseen_seeds(engine, held_out):
    q = predict_quantiles(engine.models, held_out)
    y = (held_out["true_spread_bp"] - held_out["matrix_spread"]).to_numpy()
    assert np.abs(y - q[:, 1]).mean() < 0.8 * np.abs(y).mean()


def assert_output_invariants(out):
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()
    for name in ALPHAS:
        assert (out[f"spread_lo{name}"] <= out["spread_bp"]).all()
        assert (out["spread_bp"] <= out[f"spread_hi{name}"]).all()
        assert (out[f"price_lo{name}"] <= out["clean_price"]).all()
        assert (out["clean_price"] <= out[f"price_hi{name}"]).all()
    assert (out["spread_lo95"] <= out["spread_lo90"]).all() and (out["spread_hi90"] <= out["spread_hi95"]).all()
    assert (out["price_lo95"] <= out["price_lo90"]).all() and (out["price_hi90"] <= out["price_hi95"]).all()
    assert out["data_sufficiency"].between(0, 10).all()


def test_scored_output_invariants(engine):
    assert_output_invariants(score(engine, prepare(generate_market(8))))


@settings(max_examples=15, deadline=None)
@given(st.integers(min_value=10, max_value=100_000))
def test_regime_shock_seeds_keep_invariants(engine, seed):
    """Any shocked market, not just the ones we looked at, yields finite, ordered, nested output."""
    assert_output_invariants(score(engine, prepare(generate_market(seed, n_bonds=400, shock=True))))


def test_zero_comparables_bond_is_priced_in_widest_bucket(engine):
    m = generate_market(9, n_bonds=1000)
    f = prepare(m).frame
    bond = f.loc[f["comp_count"] >= 3, "bond_id"].iloc[0]
    peers = f.loc[(f["sector"] == f.loc[f.bond_id == bond, "sector"].iloc[0])
                  & (f["rating"] == f.loc[f.bond_id == bond, "rating"].iloc[0]), "bond_id"]
    # Silence every peer in its sector and rating, and give the bond itself a trade today.
    m.trades = m.trades[~m.trades["bond_id"].isin(peers) | (m.trades["bond_id"] == bond)]
    m.trades = pd.concat([m.trades, pd.DataFrame({"bond_id": [bond], "trade_date": [VALUATION_DATE],
                                                  "size_mm": [5.0], "spread_bp": [150.0]})], ignore_index=True)
    out = score(engine, prepare(m)).set_index("bond_id").loc[bond]
    assert out["comp_count"] == 0 and out["days_since_trade"] == 0
    assert out["liquidity_bucket"] == "illiquid"  # fresh trade, but no comparables: widest bucket
    assert np.isfinite(out[["spread_bp", "price_lo95", "price_hi95"]].astype(float)).all()
    assert out["spread_lo95"] < out["spread_bp"] < out["spread_hi95"]


def test_defaulted_bond_priced_at_recovery(engine):
    m = generate_market(9, n_bonds=1000)
    m.terms.loc[0, ["defaulted", "recovery"]] = [True, 0.35]
    out = score(engine, prepare(m)).iloc[0]
    assert out["clean_price"] == out["dirty_price"] == 35.0
    assert out["accrued"] == 0.0
    assert out["price_lo95"] == out["price_hi95"] == 35.0
    assert out["review_flag"]


def coverage_with(engine, frame, alpha):
    q = predict_quantiles(engine.models, frame)
    y = (frame["true_spread_bp"] - frame["matrix_spread"]).to_numpy()
    lo, hi = interval(q, bucket_margin(engine.calibrator, frame["liquidity_bucket"].to_numpy(), alpha))
    return ((lo <= y) & (y <= hi)).mean()


def test_regime_shock_coverage_without_true_spread_feedback(engine):
    """Shock seeds: stale trades are rolled forward by the sector index inside prepare(), and the
    adaptive alphas come only from each market's own recent prints. No guarantee holds under a
    shock (exchangeability is broken), so this is a floor, five points below nominal; measured 0.88."""
    hits = []
    for seed in (7, 8, 9):
        m = generate_market(seed, shock=True)
        alphas = adapted_alphas(engine, m)
        hits.append(coverage_with(engine, labelled_frame([m]), alphas["90"]))
    assert np.mean(hits) >= 0.85


def test_adaptive_alpha_stays_near_nominal_in_a_calm_market(engine):
    alphas = adapted_alphas(engine, generate_market(8))
    for name, nominal in ALPHAS.items():
        for bucket, a in alphas[name].items():
            assert abs(a - nominal) < 0.05, f"{name}% {bucket}: alpha drifted to {a:.3f} in a calm market"


def test_adaptive_alpha_widens_when_prints_keep_missing():
    cal = {"liquid": np.linspace(-5.0, 5.0, 201)}
    q = np.tile([[-1.0, 0.0, 1.0]], (300, 1))
    buckets = np.array(["liquid"] * 300)
    far = np.full(300, 50.0)  # every print lands far outside: alpha must fall
    near = np.zeros(300)      # every print lands inside: alpha must rise
    assert adaptive_alpha(q, buckets, far, cal, 0.10, {"liquid": 0.10}, 0.005)["liquid"] < 0.10
    assert adaptive_alpha(q, buckets, near, cal, 0.10, {"liquid": 0.10}, 0.005)["liquid"] > 0.10


def test_scored_intervals_stay_nested_with_adapted_alphas(engine):
    m = generate_market(9, n_bonds=800, shock=True)
    alphas = {"90": {"liquid": 0.02, "medium": 0.2, "illiquid": -0.1}, "95": {"liquid": 0.3, "medium": 0.01,
                                                                           "illiquid": 0.5}}
    assert_output_invariants(score(engine, prepare(m), alphas=alphas))


def test_calibrator_rejects_unseen_bucket():
    cal = fit_calibrator(np.array(["liquid"] * 50), np.zeros(50), np.ones(50), np.linspace(-1, 2, 50))
    with pytest.raises(ValueError, match="illiquid"):
        bucket_margin(cal, np.array(["illiquid"]), 0.1)
