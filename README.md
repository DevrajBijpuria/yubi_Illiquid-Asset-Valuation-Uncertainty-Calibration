# Illiquid bond valuation with calibrated intervals

Prices every bond in a sparse, noisy market and gives each price a 90% and a 95% interval whose
coverage is measured on markets the engine has never seen, per liquidity bucket.
Design and results: [SUBMISSION.md](SUBMISSION.md). Bugs the AI introduced and how tests caught them:
[AI_AUDIT.md](AI_AUDIT.md).

## Run it

Requires Docker and GNU make. One command:

```sh
make run
```

This builds the image, generates the sample market (seed 7, 5,000 bonds, 250 days of trades) into
`data/`, then trains, calibrates and values it. Output lands in `out/`.

Measured on a Ryzen 7 5800HS laptop with a cold, no-cache build (`BUILD_FLAGS="--no-cache --pull"`,
base image already present): 126 s and 137 s in two runs, of which about 80 s is downloading about
67 MB of Python wheels
and about 15 to 30 s is the pipeline. The build is network-bound; with a warm cache `make run`
takes about 25 s.

- `out/valuations.csv`: one row per bond with clean price, dirty price, accrued interest, point spread,
  90% and 95% spread and price intervals, a 0 to 10 data-sufficiency score, a review flag and the
  two features that moved the model's correction most.
- `out/report.html`: intervals by liquidity bucket and, when ground truth is present, the
  calibration curve, coverage by bucket and data-sufficiency score against actual error.

Variants:

```sh
make run SEED=123              # any unseen market
make run SEED=123 SHOCK=1      # spreads widen 20 days before valuation (regime shock)
make run DATA=mydata           # your own CSVs in ./mydata (a folder inside this repo, since only
                               # the repo is mounted): terms.csv, trades.csv, curve.csv, truth.csv optional
make run BUILD_FLAGS=--no-cache   # force a clean image build
make lock                      # regenerate uv.lock and the hash-pinned requirements*.lock (needs uv)
make test                      # pytest + hypothesis + QuantLib parity, inside the test image
make bench                     # benchmark tables for SUBMISSION.md section 6, written to out/bench.md
```

Seeds 0 to 6 are used for training and calibration, so pick another seed to see out-of-sample
behaviour. Expect a single market's 90% coverage to move by about ±0.02 around 0.90: the guarantee
is an average over markets (see SUBMISSION.md section 7).

## Execution flow

```
generator ──> terms.csv, trades.csv, curve.csv, truth.csv
                │
read_market ────┤ validate schema at the boundary
                ▼
prepare     fit Nelson–Siegel curve → cash-flow matrix (bonds × periods, masked)
            → risk-free duration → roll every trade forward to the valuation date with a
              per-sector repeat-sales spread index → per-bond trade summary
            → leave-one-out comparables median
                ▼
model       LightGBM quantiles 5% / 50% / 95% of (true spread − matrix spread)
                ▼
drift check replay the last 10 days of prints (each day valued from earlier trades only);
            adaptive conformal updating moves α per bucket if prints miss more than in calm markets
                ▼
conformal   per-bucket score quantile at ceil((n+1)(1−α))/n → 90% / 95% spread intervals
                ▼
score       spreads → prices; price interval [P(s_hi), P(s_lo)]; defaulted bonds at recovery
                ▼
outputs     valuations.csv, report.html
```

Training markets are seeds 0 to 4, calibration markets seeds 5 and 6, generated fresh on every run
(about 10 seconds); no model file is stored. Nothing downstream of the generator ever reads a true
spread except training labels and calibration scores on those seven seeds.

## Reproducibility

- Base image pinned by digest in the `Dockerfile`.
- Python packages installed with `pip --require-hashes --no-deps` from `requirements.lock`
  (runtime) and `requirements-dev.lock` (tests), both exported from `uv.lock`;
  `tests/test_lockfiles.py` fails if they drift apart.
- Same seed gives a byte-identical `valuations.csv` (tested); hypothesis runs derandomized so
  `make test` gives the same result on every run.

## Input format (for your own data)

| file | columns |
|---|---|
| `terms.csv` | bond_id, sector, rating, coupon (decimal), freq (0 zero coupon, 1, 2, 4, 12), day_count (`30/360`, `ACT/365F`, `ACT/ACT`), issue_date, maturity_date, issue_size_mm, defaulted, recovery |
| `trades.csv` | bond_id, trade_date, size_mm, spread_bp (quoted spread over the curve) |
| `curve.csv` | valuation_date, tenor (years), zero_rate (continuous, decimal) |
| `truth.csv` | bond_id, true_spread_bp (optional; enables the evaluation section of the report) |

Sectors: FIN, IND, UTIL, TECH, ENERGY, TELECOM. Ratings: AAA, AA, A, BBB, BB, B.

## Layout

```
src/valuation/
  generator.py   seeded synthetic market, CSV read/write, input validation
  daycount.py    30/360 bond basis, ACT/365F, ACT/ACT (ICMA), month arithmetic
  pricing.py     Nelson–Siegel curve and fit, cash-flow matrix, price from spread, duration
  matrix.py      repeat-sales index and roll-forward, trade summaries, buckets, comparables median
  model.py       LightGBM quantile regression on the matrix residual
  conformal.py   conformalized quantile regression, Mondrian buckets, adaptive updating
  engine.py      prepare → fit → drift check → score
  report.py      report.html
  bench.py       benchmarks
tests/           invariants, QuantLib parity, edge cases, end-to-end determinism
```

## Local development without Docker

```sh
uv sync                                  # Python 3.11, exact versions from uv.lock
uv run pytest
PYTHONPATH=src uv run python -m valuation generate --seed 7 --out data
PYTHONPATH=src uv run python -m valuation run --data data --out out
```
