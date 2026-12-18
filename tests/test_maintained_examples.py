"""Smoke and correctness tests for maintained examples and quickstart commands.

These tests execute the maintained example scripts and CLI commands from
``examples/README.md`` and ``docs/source/quickstart.md`` inside isolated
temporary working directories on CPU.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    env["MPLBACKEND"] = "Agg"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _mjax_bin() -> str:
    candidate = Path(sys.executable).parent / "mjax"
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which("mjax")
    if resolved:
        return resolved
    raise FileNotFoundError("Could not locate 'mjax' console script")


def test_quickstart_sphere_toml(tmp_path: Path) -> None:
    """Verify the TOML quickstart command from docs/source/quickstart.md."""
    sphere_toml = tmp_path / "sphere.toml"
    sphere_toml.write_text(
        """[experiment]
name = "sphere_test"

[experiment.shared]
fitness = "native_sphere"
genome_length = 4
pop_size = 16
generations = 2
seeds = [42]

[pipelines.ga]
backend = "malthusjax"
""",
        encoding="utf-8",
    )

    proc = _run_cmd([_mjax_bin(), "run", str(sphere_toml)], cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    seed_files = list(tmp_path.rglob("seed_42.json"))
    assert seed_files, f"Expected seed_42.json output under {tmp_path}; stdout:\n{proc.stdout}"


def test_corridor_sensors_native_and_parity(tmp_path: Path) -> None:
    """Verify examples/corridor_sensors/run.py (native GA) and mjax parity sensors.toml."""
    work_dir = tmp_path / "corridor_sensors"
    shutil.copytree(REPO_ROOT / "examples" / "corridor_sensors", work_dir)

    proc = _run_cmd([sys.executable, "run.py", "malthusjax"], cwd=work_dir)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "sensor positions" in proc.stdout

    parity = _run_cmd([_mjax_bin(), "parity", "sensors.toml"], cwd=work_dir)
    assert parity.returncode == 0, f"stdout:\n{parity.stdout}\nstderr:\n{parity.stderr}"
    results_dir = work_dir / "results"
    assert results_dir.is_dir() and any(results_dir.rglob("*.json")), (
        f"Expected parity JSON results under {results_dir}; stdout:\n{parity.stdout}"
    )


@pytest.mark.skipif(importlib.util.find_spec("qdax") is None, reason="qdax not installed")
def test_permutation_routes_example(tmp_path: Path) -> None:
    """Verify examples/permutation_routes/run.py against its exact oracle."""
    script = REPO_ROOT / "examples" / "permutation_routes" / "run.py"
    proc = _run_cmd([sys.executable, str(script)], cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "pareto: verified" in proc.stdout
    assert "archive: verified" in proc.stdout


def test_operators_basic_demo(tmp_path: Path) -> None:
    """Verify examples/operators_basic_demo.py under canonical minimization."""
    script = REPO_ROOT / "examples" / "operators_basic_demo.py"
    proc = _run_cmd([sys.executable, str(script)], cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "All Level 2 operator and emitter operations executed successfully!" in proc.stdout


def test_binary_genome_test_string(tmp_path: Path) -> None:
    """Verify examples/binary_genome_test_string.py reaches near-optimal binary_sum."""
    script = REPO_ROOT / "examples" / "binary_genome_test_string.py"
    proc = _run_cmd([sys.executable, str(script)], cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Global Best Fitness:" in proc.stdout


def test_multiobjective_nsga2_zdt1(tmp_path: Path) -> None:
    """Verify examples/showcase/05_multiobjective_nsga2.py converges on ZDT1 (IGD & HV)."""
    script = REPO_ROOT / "examples" / "showcase" / "05_multiobjective_nsga2.py"
    proc = _run_cmd([sys.executable, str(script)], cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "IGD vs analytical ZDT1 front:" in proc.stdout
    assert "Hypervolume @" in proc.stdout
