"""CLI.

python -m valuation generate --seed 7 --out data          # write a synthetic market as CSVs
python -m valuation run --data data --out out             # value it: valuations.csv + report.html
python -m valuation bench --out out                       # benchmark table for SUBMISSION.md
"""
import argparse
import time
from pathlib import Path

from valuation.engine import adapted_alphas, fit_engine, prepare, score, top_drivers
from valuation.generator import generate_market, read_market, write_market
from valuation.report import write_report

TRAIN_SEEDS, CAL_SEEDS = range(0, 5), (5, 6)


def run(data: Path, out: Path, review_tol: float) -> None:
    t0 = time.perf_counter()
    engine = fit_engine([generate_market(s) for s in TRAIN_SEEDS], [generate_market(s) for s in CAL_SEEDS])
    t1 = time.perf_counter()
    print(f"trained on seeds {list(TRAIN_SEEDS)}, calibrated on {list(CAL_SEEDS)} in {t1 - t0:.1f}s")

    market = read_market(data)
    alphas = adapted_alphas(engine, market)
    print("adaptive alpha per bucket after replaying the last 10 days of prints: "
          + "; ".join(f"{lvl}%: " + ", ".join(f"{b} {a:.3f}" for b, a in sorted(v.items())) for lvl, v in alphas.items()))
    prep = prepare(market)
    valuations = score(engine, prep, review_tol, alphas)
    valuations["top_drivers"] = top_drivers(engine, prep.frame)
    t2 = time.perf_counter()
    print(f"valued {len(valuations)} bonds from {data} in {t2 - t1:.2f}s")

    out.mkdir(parents=True, exist_ok=True)
    valuations.to_csv(out / "valuations.csv", index=False, float_format="%.6f")
    write_report(out / "report.html", valuations, engine, prep.frame, alphas, f"Valuation report: {data}")
    print(f"wrote {out / 'valuations.csv'} and {out / 'report.html'} "
          f"({int(valuations['review_flag'].sum())} bonds flagged for review)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="valuation")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write a seeded synthetic market as CSVs")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--n-bonds", type=int, default=5000)
    g.add_argument("--n-days", type=int, default=250)
    g.add_argument("--shock", action="store_true", help="spreads widen 20 days before valuation")
    r = sub.add_parser("run", help="value a market directory")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--review-tol", type=float, default=2.0, help="flag if 90%% price interval is wider (points)")
    b = sub.add_parser("bench", help="benchmarks for SUBMISSION.md section 6")
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "generate":
        write_market(generate_market(args.seed, args.n_bonds, args.n_days, args.shock), args.out)
        print(f"wrote seed {args.seed} market ({args.n_bonds} bonds, shock={args.shock}) to {args.out}")
    elif args.command == "run":
        run(args.data, args.out, args.review_tol)
    else:
        from valuation.bench import main as bench_main
        bench_main(args.out)


if __name__ == "__main__":
    main()
