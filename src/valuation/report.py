"""Static report.html: calibration curve, coverage by liquidity bucket, score vs error.
Charts are hand-written inline SVG: no plotting dependency, nothing loaded from the network."""
import numpy as np
import pandas as pd

from valuation.conformal import bucket_margin, interval
from valuation.matrix import LIQUIDITY_BUCKETS
from valuation.model import predict_quantiles

NOMINAL = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98])
COLORS = ("#2563eb", "#ea580c")
W, H, PAD = 460, 320, 50


def _frame(title, xlabel, ylabel, ylim, yticks):
    y0, y1 = ylim
    sy = lambda v: H - PAD - (v - y0) / (y1 - y0) * (H - 2 * PAD)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-size="11" font-family="sans-serif">',
             f'<text x="{W / 2}" y="18" text-anchor="middle" font-size="13">{title}</text>',
             f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle">{xlabel}</text>',
             f'<text x="12" y="{H / 2}" transform="rotate(-90 12 {H / 2})" text-anchor="middle">{ylabel}</text>',
             f'<rect x="{PAD}" y="{PAD}" width="{W - 2 * PAD}" height="{H - 2 * PAD}" fill="none" stroke="#999"/>']
    for t in yticks:
        parts.append(f'<line x1="{PAD}" x2="{W - PAD}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#eee"/>'
                     f'<text x="{PAD - 4}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    return parts, sy


def _legend(parts, names, right=False):
    x = W - PAD - 150 if right else PAD + 8
    for i, name in enumerate(names):
        y = PAD + 14 + 16 * i
        parts.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" fill="{COLORS[i]}"/>'
                     f'<text x="{x + 14}" y="{y}">{name}</text>')


def line_svg(xs, series: dict, xlim, ylim, title, xlabel, ylabel, diagonal=False, legend_right=False) -> str:
    parts, sy = _frame(title, xlabel, ylabel, ylim, np.linspace(*ylim, 6))
    sx = lambda v: PAD + (v - xlim[0]) / (xlim[1] - xlim[0]) * (W - 2 * PAD)  # noqa: E731
    for x in xs:
        parts.append(f'<text x="{sx(x):.1f}" y="{H - PAD + 14}" text-anchor="middle">{x:g}</text>')
    if diagonal:
        lo, hi = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
        parts.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" '
                     'stroke="#999" stroke-dasharray="4"/>')
    for color, values in zip(COLORS, series.values()):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, values))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>' for x, y in zip(xs, values)]
    _legend(parts, series, legend_right)
    return "\n".join(parts + ["</svg>"])


def bar_svg(categories, series: dict, ylim, title, ylabel, hline) -> str:
    parts, sy = _frame(title, "liquidity bucket", ylabel, ylim, np.linspace(*ylim, 6))
    slot = (W - 2 * PAD) / len(categories)
    bar = slot / (len(series) + 1)
    for i, cat in enumerate(categories):
        parts.append(f'<text x="{PAD + slot * (i + 0.5):.1f}" y="{H - PAD + 14}" text-anchor="middle">{cat}</text>')
        for j, (color, values) in enumerate(zip(COLORS, series.values())):
            x, top = PAD + slot * i + bar * (j + 0.5), sy(max(values[i], ylim[0]))
            parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar:.1f}" height="{H - PAD - top:.1f}" '
                         f'fill="{color}"><title>{values[i]:.3f}</title></rect>')
    parts.append(f'<line x1="{PAD}" x2="{W - PAD}" y1="{sy(hline):.1f}" y2="{sy(hline):.1f}" '
                 'stroke="black" stroke-dasharray="4"/>')
    _legend(parts, series)
    return "\n".join(parts + ["</svg>"])


def evaluation(engine, frame: pd.DataFrame, alpha90) -> dict:
    """Coverage numbers against ground truth; only possible on synthetic data.
    `alpha90` is the 90% level actually used for the valuations (per bucket after adaptive updating)."""
    f = frame[~frame["defaulted"]]
    q = predict_quantiles(engine.models, f)
    y = (f["true_spread_bp"] - f["matrix_spread"]).to_numpy()
    buckets = f["liquidity_bucket"].to_numpy()
    curve = []
    for level in NOMINAL:
        lo, hi = interval(q, bucket_margin(engine.calibrator, buckets, 1 - level))
        curve.append(((lo <= y) & (y <= hi)).mean())
    lo, hi = interval(q, bucket_margin(engine.calibrator, buckets, alpha90))
    rows = []
    for b in LIQUIDITY_BUCKETS:
        m = buckets == b
        rows.append({
            "bucket": b, "bonds": int(m.sum()),
            "raw_coverage90": ((q[m, 0] <= y[m]) & (y[m] <= q[m, 2])).mean(),
            "conformal_coverage90": ((lo[m] <= y[m]) & (y[m] <= hi[m])).mean(),
            "mean_width90_bp": (hi[m] - lo[m]).mean(),
            "mae_bp": np.abs(y[m] - q[m, 1]).mean(),
        })
    return {"curve": np.array(curve), "by_bucket": pd.DataFrame(rows),
            "abs_error": np.abs(y - q[:, 1]), "width": hi - lo}


def write_report(path, valuations: pd.DataFrame, engine, frame: pd.DataFrame, alphas: dict, title: str) -> None:
    v = valuations[~valuations["defaulted"]]
    width = v["spread_hi90"] - v["spread_lo90"]
    summary = pd.DataFrame({
        "bonds": v.groupby("liquidity_bucket").size(),
        "mean 90% width (bp)": width.groupby(v["liquidity_bucket"]).mean(),
        "mean 90% price width": (v["price_hi90"] - v["price_lo90"]).groupby(v["liquidity_bucket"]).mean(),
        "flagged for review": v.groupby("liquidity_bucket")["review_flag"].sum(),
    }).reindex(list(LIQUIDITY_BUCKETS))
    parts = [f"<h1>{title}</h1>",
             f"<p>{len(valuations)} bonds valued, {int(valuations['review_flag'].sum())} flagged for review "
             f"({int(valuations['defaulted'].sum())} defaulted, priced at recovery).</p>",
             "<h2>Intervals by liquidity bucket</h2>", summary.to_html(float_format="%.2f"),
             "<h2>Drift check</h2><p>Working alpha per bucket after replaying the last 10 days of prints "
             "(nominal 0.10 and 0.05; lower means intervals were widened because recent prints fell outside "
             "them more often than in calm markets).</p>",
             pd.DataFrame(alphas).rename(columns=lambda c: f"alpha for {c}%").reindex(list(LIQUIDITY_BUCKETS))
             .to_html(float_format="%.3f")]

    if "true_spread_bp" in frame and frame["true_spread_bp"].notna().all():
        ev = evaluation(engine, frame, alphas["90"])
        calib = line_svg(NOMINAL, {"conformal intervals": ev["curve"]}, (0.45, 1.0), (0.45, 1.0),
                         "Calibration curve", "nominal coverage", "empirical coverage", diagonal=True)
        bb = ev["by_bucket"]
        bars = bar_svg(list(bb["bucket"]), {"GBM quantiles (raw)": bb["raw_coverage90"].to_numpy(),
                                            "+ conformal": bb["conformal_coverage90"].to_numpy()},
                       (0.5, 1.0), "90% coverage by liquidity bucket", "coverage", hline=0.9)

        score = v["data_sufficiency"].to_numpy()
        edges = [-0.1, 2, 4, 6, 8, 10]
        band = np.digitize(score, edges[1:-1])
        err = np.array([ev["abs_error"][band == k].mean() for k in range(5) if (band == k).any()])
        wid = np.array([ev["width"][band == k].mean() / 3.29 for k in range(5) if (band == k).any()])
        mids = np.array([(edges[k] + edges[k + 1]) / 2 for k in range(5) if (band == k).any()])
        top = float(np.ceil(max(err.max(), wid.max()) / 10) * 10)
        score_plot = line_svg(np.round(mids, 1), {"mean |error| (bp)": err, "90% width / 3.29 (bp)": wid},
                              (0, 10), (0, top), "Input-data score vs actual error",
                              "data-sufficiency score (band midpoint)", "basis points",
                              legend_right=True)

        parts += ["<h2>Evaluation against ground truth</h2>",
                  "<p>Available because the market is synthetic. Coverage is of the true fair spread. The table "
                  "uses the alphas above; the calibration curve uses nominal levels.</p>",
                  bb.to_html(index=False, float_format="%.3f"), calib, bars,
                  "<p>A vendor-style score counts input data; the interval measures likely error. "
                  "Width / 3.29 is the error scale a 90% normal interval implies.</p>", score_plot]

    html = ("<!doctype html><html><head><meta charset='utf-8'><title>Valuation report</title>"
            "<style>body{font-family:sans-serif;max-width:960px;margin:2em auto;padding:0 16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}"
            "svg{max-width:100%;margin:1em 1em 0 0}</style></head><body>"
            + "\n".join(parts) + "</body></html>")
    path.write_text(html, encoding="utf-8")
