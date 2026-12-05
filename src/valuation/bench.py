"""Benchmarks for SUBMISSION.md section 6. Train seeds 0-4, calibrate 5-6, test 7-9 (5,000 bonds each)."""
import os
import platform
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import psutil

from valuation.conformal import adaptive_stream, bucket_margin, interval
from valuation.engine import fit_engine, labelled_frame, prepare, score
from valuation.generator import generate_market
from valuation.matrix import LIQUIDITY_BUCKETS
from valuation.model import predict_quantiles
from valuation.pricing import clean_price

TRAIN, CAL, TEST = range(0, 5), (5, 6), (7, 8, 9)
LATENCY_RUNS = 50


def environment() -> str:
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        names = [ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                 if ln.startswith("model name")]
        cpu = names[0] if names else cpu
    return (f"CPU: {cpu}, {os.cpu_count()} logical cores; RAM: {psutil.virtual_memory().total / 2**30:.1f} GiB; "
            f"{platform.platform()}; Python {platform.python_version()}; numpy {np.__version__}, "
            f"pandas {pd.__version__}, lightgbm {lightgbm.__version__}")


def coverage_table(engine, frame, q, alpha=0.10) -> pd.DataFrame:
    y = (frame["true_spread_bp"] - frame["matrix_spread"]).to_numpy()
    buckets = frame["liquidity_bucket"].to_numpy()
    lo, hi = interval(q, bucket_margin(engine.calibrator, buckets, alpha))
    rows = []
    for b in (*LIQUIDITY_BUCKETS, "all"):
        m = np.ones(len(y), bool) if b == "all" else buckets == b
        rows.append({
            "bucket": b, "bonds": int(m.sum()),
            "raw_cov90": ((q[m, 0] <= y[m]) & (y[m] <= q[m, 2])).mean(),
            "raw_width90": (q[m, 2] - q[m, 0]).mean(),
            "conf_cov90": ((lo[m] <= y[m]) & (y[m] <= hi[m])).mean(),
            "conf_width90": (hi[m] - lo[m]).mean(),
            "mae_matrix": np.abs(y[m]).mean(),
            "mae_gbm": np.abs(y[m] - q[m, 1]).mean(),
        })
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def latency_ms(fn) -> tuple[float, float]:
    fn()  # warm-up
    times = []
    for _ in range(LATENCY_RUNS):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 99))


def main(out: Path) -> None:
    env = environment()
    print(env)
    t0 = time.perf_counter()
    engine = fit_engine([generate_market(s) for s in TRAIN], [generate_market(s) for s in CAL])
    print(f"fit (train {list(TRAIN)}, calibrate {list(CAL)}): {time.perf_counter() - t0:.1f}s")

    held = labelled_frame([generate_market(s) for s in TEST])
    q = predict_quantiles(engine.models, held)
    cov = coverage_table(engine, held, q)
    cov95 = coverage_table(engine, held, q, alpha=0.05)

    shocked = labelled_frame([generate_market(s, shock=True) for s in TEST])
    qs = predict_quantiles(engine.models, shocked)
    ys = (shocked["true_spread_bp"] - shocked["matrix_spread"]).to_numpy()
    bs = shocked["liquidity_bucket"].to_numpy()
    lo, hi = interval(qs, bucket_margin(engine.calibrator, bs, 0.10))
    static_cov, static_width = ((lo <= ys) & (ys <= hi)).mean(), (hi - lo).mean()
    order = np.random.default_rng(0).permutation(len(ys))
    aci_covered, aci_width = adaptive_stream(qs[order], bs[order], ys[order], engine.calibrator, 0.10)

    market = generate_market(TEST[0])

    def matrix_only():
        p = prepare(market)
        return clean_price(p.cashflows, p.curve, p.frame["matrix_spread"].to_numpy() / 1e4)

    def with_gbm():
        p = prepare(market)
        qq = p.frame["matrix_spread"].to_numpy()[:, None] + predict_quantiles(engine.models, p.frame)
        return [clean_price(p.cashflows, p.curve, qq[:, j] / 1e4) for j in range(3)]

    lat = {"matrix": latency_ms(matrix_only), "gbm": latency_ms(with_gbm),
           "conformal": latency_ms(lambda: score(engine, prepare(market)))}

    liquid, illiquid, total = (cov.set_index("bucket").loc[b] for b in ("liquid", "illiquid", "all"))
    fmt = lambda p: f"{p[0]:.0f} / {p[1]:.0f} ms"  # noqa: E731
    table = "\n".join([
        "| Metric | Matrix only | + GBM | + Conformal |",
        "|---|---|---|---|",
        f"| Spread MAE (bp) | {total.mae_matrix:.1f} | {total.mae_gbm:.1f} | — |",
        f"| 90% coverage: liquid / illiquid | — | {liquid.raw_cov90:.3f} / {illiquid.raw_cov90:.3f} | "
        f"{liquid.conf_cov90:.3f} / {illiquid.conf_cov90:.3f} |",
        f"| Mean 90% width (bp) | — | {total.raw_width90:.1f} | {total.conf_width90:.1f} |",
        f"| Coverage after shock (ACI on/off) | — | — | {aci_covered.mean():.3f} / {static_cov:.3f} |",
        f"| Scoring latency p50/p99 (5k bonds) | {fmt(lat['matrix'])} | {fmt(lat['gbm'])} | "
        f"{fmt(lat['conformal'])} |",
    ])
    detail = "\n\n".join([
        "## Section 6 table\n\n" + table,
        "## 90% intervals by liquidity bucket (held-out seeds 7-9)\n\n" + markdown(cov),
        "## 95% intervals by liquidity bucket\n\n" + cov95[["bucket", "bonds", "conf_cov90", "conf_width90"]]
        .rename(columns={"conf_cov90": "conf_cov95", "conf_width90": "conf_width95"}).pipe(markdown),
        f"## Regime shock (seeds 7-9, shock=True)\n\nStatic conformal: coverage {static_cov:.3f}, "
        f"mean width {static_width:.1f} bp.\nAdaptive (gamma 0.02, random arrival order): coverage "
        f"{aci_covered.mean():.3f}, mean width {aci_width.mean():.1f} bp.",
        f"## Latency\n\n{LATENCY_RUNS} timed runs per mode after one warm-up; each run prepares features "
        "for 5,000 bonds from the raw trade tape and prices them.",
        "## Environment\n\n" + env,
    ])
    print("\n" + detail)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.md").write_text("# Benchmark results\n\n" + detail + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'bench.md'}")
