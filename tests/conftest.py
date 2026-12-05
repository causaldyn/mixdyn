"""JAX in double precision, as the engine runs: `chc.allocation` refuses to plan in single, and a
response built in single keeps its rounded parameters.

Every run ends with its skips counted by reason, a module skipped whole counted once. A test that
needs the bench (`causaldyn_bench`, which enters through `PYTHONPATH`, never the lock) skips
without it, so a run that holds the bench to its claims passes `--require-bench`, and any skip
whose reason names the bench then fails the run."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager

import jax
import pytest

jax.config.update("jax_enable_x64", True)


@contextmanager
def _single_precision() -> Generator[None]:
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.fixture
def single_precision() -> Callable[[], AbstractContextManager[None]]:
    """Single precision inside a `with` block. Not `jax.enable_x64`, which jax 0.4.31, the floor,
    lacks, nor `jax.experimental.enable_x64`, which jax 0.12 removed."""
    return _single_precision


BENCH = "causaldyn_bench"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-bench",
        action="store_true",
        help=f"fail the run if any test skips for a reason that names {BENCH}",
    )


def skip_reasons(config: pytest.Config) -> Counter[str]:
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    reasons: Counter[str] = Counter()
    for report in reporter.stats.get("skipped", []) if reporter else []:
        _, _, reason = report.longrepr
        reasons[reason.removeprefix("Skipped: ")] += 1
    return reasons


def bench_skipped(config: pytest.Config) -> bool:
    return config.getoption("--require-bench") and any(
        BENCH in reason for reason in skip_reasons(config)
    )


def pytest_sessionfinish(session: pytest.Session) -> None:
    if bench_skipped(session.config):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    reasons = skip_reasons(config)
    if not reasons:
        return
    terminalreporter.section("skips by reason")
    for reason, count in reasons.most_common():
        terminalreporter.write_line(f"{count:5d}  {reason}")
    if bench_skipped(config):
        terminalreporter.write_line(
            f"--require-bench: a test skipped for want of {BENCH}", red=True
        )
