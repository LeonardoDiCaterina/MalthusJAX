#!/usr/bin/env python3
"""Export a double-blind anonymized artifact bundle for peer review.

Copies source, docs, configs, examples, tests, and scripts into a target directory,
excludes .git/caches/large raw results and internal planning notes, scrubs identifying
author/repo/cluster-path strings, and writes a top-level ARTIFACT_README.md.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".hypothesis",
    ".benchmarks",
    ".vscode",
    "__pycache__",
    "dist",
    "logs",
    "results",
    "tmp",
    "audit",
    "docs/_build",
}

EXCLUDE_FILENAMES = {
    ".DS_Store",
    ".coverage",
    "export_anonymous_artifact.py",
    "export_telo_artifact.py",
    "TELO_HANDOFF.md",
    "TELO_SUBMISSION_PLAN.md",
}

TEXT_EXTS = {".py", ".md", ".toml", ".txt", ".json", ".sh", ".rst", ".yml", ".yaml", ".ipynb"}
TEXT_FILENAMES = {"LICENSE", "Makefile"}

SCRUB_PATTERNS = [
    (
        re.compile(r"https?://github\.com/LeonardoDiCaterina/MalthusJAX", re.I),
        "https://anonymous.example.org/malthusjax",
    ),
    (
        re.compile(r"https?://malthusjax\.readthedocs\.io[^\s\"']*", re.I),
        "https://anonymous.example.org/malthusjax/docs",
    ),
    (re.compile(r"Leonardo\s*Di\s*Caterina", re.I), "Anonymous Author"),
    (re.compile(r"LeonardoDiCaterina", re.I), "anonymous_author"),
    (re.compile(r"20240485@novaims\.unl\.pt", re.I), "anonymous@example.org"),
    (re.compile(r"/home/20240485/[^\s\"']+"), "<CLUSTER_RUN_DIR>"),
    (re.compile(r"/Users/leonardodicaterina/[^\s\"']+"), "<LOCAL_WORKSPACE>"),
]


def render_artifact_readme(venue: str) -> str:
    return f"""# MalthusJAX — Double-Blind Artifact Bundle ({venue})

This bundle contains the anonymized source code, configuration files, maintained examples,
test suites, and reproduction scripts for double-blind artifact evaluation.

## 1. Environment Setup (Python 3.12+, CPU)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export JAX_PLATFORMS=cpu
python -m pip install --upgrade pip
python -m pip install -e ".[dev,examples,evosax,qdax,stats]"
```

## 2. Fast CPU Verification & Maintained Examples

```bash
# Timing, registry, API ergonomics, and maintained example smoke suites
JAX_PLATFORMS=cpu MPLBACKEND=Agg pytest --no-cov -q \\
  tests/composer/test_timing_contract.py \\
  tests/composer/test_engine_registry.py \\
  tests/test_p1_ergonomics.py \\
  tests/test_maintained_examples.py

# Controlled 1x2P vs 2xP searchsorted batching parity & HLO smoke check
JAX_PLATFORMS=cpu python scripts/smoke_second_gpu_batching.py --preset smoke
```

## 3. Wheel Build & Packaging Check

```bash
python -m pip wheel --no-deps --wheel-dir /tmp/mjax-wheel .
python scripts/check_wheel.py /tmp/mjax-wheel/malthusjax-*.whl
```

## 4. Paper Study Protocols

- **Primary Parity & Speed Benchmark (64,800 GPU runs):** `configs/publication/part1_confirmatory.json`, `scripts/run_publication_part1_confirmatory.py`, `docs/part1_confirmatory_v2_artifact_spec.md`
- **Cross-Architecture Batching & EvoX Spot-Check:** `scripts/smoke_second_gpu_batching.py`, `scripts/smoke_evox_spotcheck.py`
- **Cross-Paradigm RL & Multi-Objective Island Studies:** `configs/publication/study_v2.json`, `examples/generate_empirical_paper_curves.py`
"""


def should_skip(rel: Path) -> bool:
    parts = rel.parts
    for i in range(len(parts)):
        sub = "/".join(parts[: i + 1])
        if parts[i] in EXCLUDE_DIRS or sub in EXCLUDE_DIRS:
            return True
    if parts and parts[-1] in EXCLUDE_FILENAMES:
        return True
    return False


def export_bundle(repo_root: Path, out_dir: Path, venue: str = "Double-Blind Review") -> int:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src in repo_root.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(repo_root)
        if should_skip(rel):
            continue
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in TEXT_EXTS or src.name in TEXT_FILENAMES:
            text = src.read_text(encoding="utf-8", errors="replace")
            for pat, repl in SCRUB_PATTERNS:
                text = pat.sub(repl, text)
            dst.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        copied += 1

    (out_dir / "ARTIFACT_README.md").write_text(render_artifact_readme(venue), encoding="utf-8")
    return copied


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        required=True,
        help="Target directory for anonymized bundle",
    )
    p.add_argument(
        "--venue",
        type=str,
        default="Double-Blind Review",
        help="Venue label written into ARTIFACT_README.md header",
    )
    args = p.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    count = export_bundle(repo_root, args.output, venue=args.venue)
    print(f"Exported {count} anonymized files to {args.output}")


if __name__ == "__main__":
    main()
