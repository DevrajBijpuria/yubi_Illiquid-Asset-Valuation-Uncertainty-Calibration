import pytest
from hypothesis import settings

# Frozen-commit reproducibility: every run of `make test` draws the same examples, so the result
# never depends on luck. Wide random search is done separately (and found the stub bug); its
# counterexamples are pinned with @example.
settings.register_profile("frozen", derandomize=True, deadline=None)
settings.load_profile("frozen")

from valuation.engine import fit_engine, labelled_frame
from valuation.generator import generate_market

TRAIN_SEEDS, CAL_SEEDS, TEST_SEEDS = range(0, 5), (5, 6), (7, 8, 9)


@pytest.fixture(scope="session")
def engine():
    return fit_engine([generate_market(s) for s in TRAIN_SEEDS], [generate_market(s) for s in CAL_SEEDS])


@pytest.fixture(scope="session")
def held_out():
    """Labelled rows from seeds the engine never saw in training or calibration."""
    return labelled_frame([generate_market(s) for s in TEST_SEEDS])
