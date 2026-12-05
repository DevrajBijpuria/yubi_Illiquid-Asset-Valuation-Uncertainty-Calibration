"""Engine: market -> per-bond features -> point spread, calibrated intervals, prices."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from valuation.conformal import bucket_margin, fit_calibrator, interval
from valuation.generator import RATINGS, SECTORS, Market
from valuation.matrix import (bond_observations, duration_bucket, liquidity_bucket,
                              matrix_spread)
from valuation.model import FEATURES, fit_quantile_models, predict_quantiles
from valuation.pricing import (CashFlows, build_cashflows, clean_price, fit_nelson_siegel,
                               risk_free_duration)


@dataclass
class Prepared:
    frame: pd.DataFrame  # one row per bond: identifiers, features, matrix spread, truth if known
    cashflows: CashFlows
    curve: tuple          # fitted Nelson-Siegel parameters


def prepare(market: Market) -> Prepared:
    terms = market.terms.reset_index(drop=True)
    valuation_date = market.curve["valuation_date"].to_numpy().astype("datetime64[D]")[0]
    curve = fit_nelson_siegel(market.curve["tenor"].to_numpy(float), market.curve["zero_rate"].to_numpy(float))
    cf = build_cashflows(terms, valuation_date)
    duration = risk_free_duration(cf, curve)
    obs = bond_observations(terms["bond_id"], market.trades, valuation_date)
    defaulted = terms["defaulted"].to_numpy(bool)
    own = np.where(defaulted, np.nan, obs["obs_spread"].to_numpy(float))  # defaulted bonds are no comparable
    s_matrix, dispersion, n_comps = matrix_spread(terms["sector"].to_numpy(), terms["rating"].to_numpy(),
                                                  duration_bucket(duration), own)
    days = obs["days_since_trade"].to_numpy()
    frame = pd.DataFrame({
        "bond_id": terms["bond_id"],
        "sector": terms["sector"],
        "rating": terms["rating"],
        "defaulted": defaulted,
        "recovery": terms["recovery"].to_numpy(float),
        # A bond with no traded comparable is valued off the rating curve: always the widest bucket.
        "liquidity_bucket": np.where(n_comps == 0, "illiquid", liquidity_bucket(days)),
        # model features
        "rating_code": pd.Categorical(terms["rating"], categories=RATINGS).codes.astype(int),  # AAA=0 .. B=5
        "sector_code": pd.Categorical(terms["sector"], categories=SECTORS).codes.astype(int),
        "duration": duration,
        "coupon": terms["coupon"].to_numpy(float),
        "log_issue_size": np.log(terms["issue_size_mm"].to_numpy(float)),
        "days_since_trade": days,
        "comp_dispersion": dispersion,
        "comp_count": n_comps,
        "own_gap": own - s_matrix,  # NaN when the bond has no trade; LightGBM routes NaN natively
        "matrix_spread": s_matrix,
    })
    if len(market.truth):
        frame = frame.merge(market.truth, on="bond_id", how="left")
    return Prepared(frame, cf, curve)


ALPHAS = {"90": 0.10, "95": 0.05}


@dataclass
class Engine:
    models: list            # LightGBM boosters for residual quantiles 0.05 / 0.5 / 0.95
    calibrator: dict        # liquidity bucket -> sorted conformal scores; read-only once fitted


def labelled_frame(markets: list[Market]) -> pd.DataFrame:
    """Prepared rows with known truth, defaulted bonds removed (they are not priced off a spread)."""
    frame = pd.concat([prepare(m).frame for m in markets], ignore_index=True)
    return frame[~frame["defaulted"] & frame["true_spread_bp"].notna()].reset_index(drop=True)


def fit_engine(train: list[Market], calibration: list[Market]) -> Engine:
    """Train on one set of markets, calibrate on a disjoint set: no bond is in both."""
    models = fit_quantile_models(labelled_frame(train))
    cal = labelled_frame(calibration)
    q = predict_quantiles(models, cal)
    y = (cal["true_spread_bp"] - cal["matrix_spread"]).to_numpy()
    return Engine(models, fit_calibrator(cal["liquidity_bucket"].to_numpy(), q[:, 0], q[:, 2], y))


def score(engine: Engine, prep: Prepared, review_tol: float = 2.0) -> pd.DataFrame:
    """Value every bond: point spread and price, 90% / 95% intervals, sufficiency score, review flag."""
    f = prep.frame
    q = predict_quantiles(engine.models, f)
    base = f["matrix_spread"].to_numpy()
    buckets = f["liquidity_bucket"].to_numpy()
    defaulted = f["defaulted"].to_numpy()

    out = f[["bond_id", "sector", "rating", "defaulted", "liquidity_bucket", "days_since_trade",
             "comp_count"]].copy()
    spreads = {"spread_bp": base + q[:, 1]}
    for name, alpha in ALPHAS.items():
        lo, hi = interval(q, bucket_margin(engine.calibrator, buckets, alpha))
        spreads[f"spread_lo{name}"], spreads[f"spread_hi{name}"] = base + lo, base + hi

    def price(spread_bp):
        return clean_price(prep.cashflows, prep.curve, spread_bp / 1e4)

    recovery_price = 100.0 * f["recovery"].to_numpy()
    accrued = prep.cashflows.accrued
    clean = price(spreads["spread_bp"])
    prices = {
        "clean_price": clean,
        "accrued": accrued,
        "dirty_price": clean + accrued,
    }
    for name in ALPHAS:  # price falls as spread rises, so the high spread gives the low price
        prices[f"price_lo{name}"] = price(spreads[f"spread_hi{name}"])
        prices[f"price_hi{name}"] = price(spreads[f"spread_lo{name}"])

    # Defaulted bonds trade flat at recovery: no accrued, no spread, no statistical interval.
    for key in spreads:
        out[key] = np.where(defaulted, 0.0, spreads[key])
    for key, value in prices.items():
        flat = 0.0 if key == "accrued" else recovery_price
        out[key] = np.where(defaulted, flat, value)

    # Input-quantity score in the style of vendor scores: own-trade freshness and comparable count.
    # Deliberately not derived from the interval, so the report can show the two disagree.
    freshness = np.exp(-f["days_since_trade"].to_numpy() / 30.0)
    breadth = np.minimum(f["comp_count"].to_numpy(), 10) / 10.0
    out["data_sufficiency"] = np.round(10.0 * (0.6 * freshness + 0.4 * breadth), 1)
    out["review_flag"] = defaulted | ((out["price_hi90"] - out["price_lo90"]) > review_tol)
    return out


def top_drivers(engine: Engine, frame: pd.DataFrame, k: int = 2) -> list[str]:
    """Features with the largest SHAP contribution to each bond's point correction."""
    contrib = engine.models[1].predict(frame[FEATURES], pred_contrib=True)[:, :-1]
    order = np.argsort(-np.abs(contrib), axis=1, kind="stable")[:, :k]
    return [";".join(FEATURES[j] for j in row) for row in order]
