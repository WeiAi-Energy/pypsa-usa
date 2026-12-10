"""The wait for a Gurobi token server that cannot be reached."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

gurobipy = pytest.importorskip("gurobipy")

import solve_network
from linopy.solvers import Gurobi

UNREACHABLE = "Failed to connect to token server 'license.example' (port 16325)"


@pytest.fixture
def attempts(monkeypatch):
    """Errors the next attempts raise (None: success), on a clock that only sleep moves."""
    errors, clock = [], {"now": 0.0, "calls": 0}

    def resolve_env(self, env):
        clock["calls"] += 1
        error = errors.pop(0) if len(errors) > 1 else errors[0]
        if error:
            raise gurobipy.GurobiError(gurobipy.GRB.Error.NO_LICENSE, error)
        return env

    monkeypatch.setattr(Gurobi, "_resolve_env", resolve_env)
    monkeypatch.setattr(solve_network.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(solve_network.time, "sleep", lambda s: clock.update(now=clock["now"] + s))
    solve_network.retry_gurobi_license()
    return errors, clock


def test_waits_out_an_outage(attempts):
    errors, clock = attempts
    errors += [UNREACHABLE, UNREACHABLE, None]
    assert Gurobi._resolve_env(None, "env") == "env"
    assert clock == {"now": 2 * solve_network.LICENSE_RETRY_INTERVAL, "calls": 3}


def test_gives_up_at_the_limit(attempts):
    errors, clock = attempts
    errors.append(UNREACHABLE)
    with pytest.raises(gurobipy.GurobiError, match="token server"):
        Gurobi._resolve_env(None, "env")
    assert clock["now"] == solve_network.LICENSE_RETRY_LIMIT


def test_other_license_errors_are_raised_at_once(attempts):
    errors, clock = attempts
    errors.append("License expired 2026-01-01")
    with pytest.raises(gurobipy.GurobiError, match="expired"):
        Gurobi._resolve_env(None, "env")
    assert clock == {"now": 0.0, "calls": 1}


def test_wraps_only_once(attempts):
    wrapped = Gurobi._resolve_env
    solve_network.retry_gurobi_license()
    assert Gurobi._resolve_env is wrapped
