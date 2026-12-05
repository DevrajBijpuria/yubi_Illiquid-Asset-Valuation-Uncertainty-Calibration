"""LightGBM quantile regression on the matrix residual y = true spread - matrix spread."""
import lightgbm as lgb
import numpy as np

FEATURES = ["rating_code", "sector_code", "duration", "coupon", "log_issue_size",
            "days_since_trade", "comp_dispersion", "comp_count", "own_gap", "matrix_spread"]
QUANTILES = (0.05, 0.5, 0.95)  # lower base quantile, point, upper base quantile
NUM_ROUNDS = 300
PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "seed": 0,
    "deterministic": True,   # with force_row_wise: same data + same threads -> bit-identical trees
    "force_row_wise": True,
    "verbose": -1,
}


def fit_quantile_models(frame) -> list[lgb.Booster]:
    data = lgb.Dataset(frame[FEATURES], label=frame["true_spread_bp"] - frame["matrix_spread"],
                       categorical_feature=["sector_code"], free_raw_data=False)
    return [lgb.train({**PARAMS, "objective": "quantile", "alpha": q}, data, num_boost_round=NUM_ROUNDS)
            for q in QUANTILES]


def predict_quantiles(models, frame) -> np.ndarray:
    """(n, 3) residual quantiles. Separately trained quantile models can cross; sorting each row
    (monotone rearrangement) fixes that and never makes an estimate worse."""
    preds = np.column_stack([m.predict(frame[FEATURES]) for m in models])
    return np.sort(preds, axis=1)
