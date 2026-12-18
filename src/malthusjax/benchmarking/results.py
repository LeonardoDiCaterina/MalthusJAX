"""Data structures for storing and manipulating benchmark outcomes.

This module defines :class:`RunResult` and :class:`ExperimentResult` which
record per-seed histories, summary metrics, errors, and timing information.
Utilities for serialization/deserialization and simple aggregation are
provided, along with :class:`ComparisonResult` for aligning multiple
pipelines.
"""

from __future__ import annotations

import json
import math
import statistics

import jax
import numpy as np

try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def standard_json(value):
    """Unavailable numeric values serialize as null, never nonstandard JSON NaN."""
    if isinstance(value, dict):
        return {str(k): standard_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [standard_json(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        return standard_json(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {
        "unserializable_type": type(value).__module__ + "." + type(value).__qualname__,
        "repr": repr(value),
    }


@dataclass
class RunResult:
    """Immutable record of a single seeded engine execution.

    Instances capture the seed value, success status, computed numeric
    metrics and generation history, plus optional timing data, artifact paths
    and error messages.  A UTC timestamp is recorded on creation.
    """

    seed: int
    status: str  # e.g., "success", "failure", "timeout", "error"
    metrics: Dict[str, float]
    history: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)
    duration_seconds: Optional[float] = None
    timings: Optional[Dict[str, float]] = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    timing_metadata: Dict[str, Any] = field(default_factory=dict)
    timing_record: Dict[str, Any] = field(default_factory=dict)
    metric_metadata: Dict[str, Any] = field(default_factory=dict)
    unavailable_metrics: Dict[str, str] = field(default_factory=dict)
    solution: Optional[Dict[str, Any]] = None
    initialization: Dict[str, Any] = field(default_factory=dict)
    output_status: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the object to a JSON-friendly dictionary.

        The ISO-formatted ``created_at`` timestamp is included directly.
        """
        invalid = dict(self.unavailable_metrics)
        for name, value in self.metrics.items():
            try:
                if not math.isfinite(float(value)):
                    invalid[name] = repr(value)
            except (ValueError, TypeError):
                if value is None:
                    invalid.setdefault(name, "unavailable")
        status = (
            "invalid" if self.status == "success" and "best_fitness" in invalid else self.status
        )
        return standard_json(
            {
                "seed": self.seed,
                "status": status,
                "unavailable_metrics": invalid,
                "metrics": self.metrics,
                "history": self.history,
                "artifacts": self.artifacts,
                "solution": self.solution,
                "initialization": self.initialization,
                "output_status": self.output_status,
                "duration_seconds": self.duration_seconds,
                "timings": self.timings,
                "timing_metadata": self.timing_metadata,
                "metric_metadata": self.metric_metadata,
                "timing_record": self.timing_record
                or {"status": "legacy/unknown", "reason": "No versioned timing record"},
                "error": self.error,
                "created_at": self.created_at.isoformat(),
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    @property
    def summary(self) -> Dict[str, float]:
        """Backward-compatible accessor returning the numeric metrics.

        Some callers expect a ``.summary`` attribute on run objects; expose
        it as a simple mapping to the already-stored ``metrics`` dict.
        """
        return self.metrics

    def load_artifact(self, name: str) -> Dict[str, np.ndarray]:
        """Load a named ``.npz`` artifact recorded in :attr:`artifacts`.

        Parameters
        ----------
        name : str
            Artifact key (e.g. ``"archive"`` or ``"pareto"``).

        Returns
        -------
        Dict[str, np.ndarray]
            Mapping from array names to eagerly loaded NumPy arrays.
        """
        if name not in self.artifacts:
            raise KeyError(
                f"Artifact {name!r} not present on RunResult (available: {sorted(self.artifacts)})"
            )
        path = Path(self.artifacts[name])
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def load_archive(self) -> Dict[str, np.ndarray]:
        """Load the exported QD archive (``run.artifacts['archive']``)."""
        return self.load_artifact("archive")

    def load_pareto(self) -> Dict[str, np.ndarray]:
        """Load the exported Pareto front (``run.artifacts['pareto']``)."""
        return self.load_artifact("pareto")

    def best_solution_array(self) -> Optional[np.ndarray]:
        """Return ``self.solution['value']`` as a NumPy array, or ``None`` if unavailable."""
        if self.solution is None or "value" not in self.solution:
            return None
        return np.asarray(self.solution["value"])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunResult":
        """Reconstruct a :class:`RunResult` from a dictionary produced by
        :meth:`to_dict`.

        The *created_at* field is parsed from ISO format if present, or
        defaulted to the current UTC time.
        """
        d = dict(data)
        created = d.get("created_at")
        if isinstance(created, str):
            d["created_at"] = datetime.fromisoformat(created)
        elif created is None:
            d["created_at"] = datetime.now(timezone.utc)
        return cls(
            seed=d["seed"],
            status=d["status"],
            metrics=d.get("metrics", {}),
            history=d.get("history", []),
            artifacts=d.get("artifacts", {}),
            solution=d.get("solution"),
            initialization=d.get("initialization") or {},
            output_status=d.get("output_status") or {},
            duration_seconds=d.get("duration_seconds"),
            timings=d.get("timings"),
            timing_metadata=d.get("timing_metadata") or {},
            metric_metadata=d.get("metric_metadata") or {},
            unavailable_metrics=d.get("unavailable_metrics") or {},
            timing_record=d.get("timing_record")
            or {"status": "legacy/unknown", "reason": "No versioned timing record"},
            error=d.get("error"),
            created_at=d["created_at"],
        )

    @classmethod
    def from_json(cls, data: str) -> "RunResult":
        """Create a :class:`RunResult` from a JSON string."""
        return cls.from_dict(json.loads(data))


@dataclass
class ExperimentResult:
    """Result object from a single experiment run with multiple seeds.

    Returned by :meth:`Composer.quick_run`, an :class:`ExperimentResult`
    aggregates multiple independent evolutionary runs (one per seed) and
    provides methods to extract summary statistics and convergence histories.

    Attributes
    ----------
    name : str
        Experiment identifier (usually the ``experiment_name`` param from
        :meth:`Composer.quick_run`).
    runs : List[RunResult]
        Individual run records (one :class:`RunResult` per seed).
    metadata : Dict[str, Any]
        Arbitrary experiment metadata (e.g., config, timestamps).
    created_at : datetime
        UTC timestamp of result creation.
    schema_version : str
        Version string for serialization format (default: "0.1").

    Notes
    -----
    **Typical Workflow**:

    1. Call :meth:`Composer.quick_run(...) <Composer.quick_run>` -> returns
       :class:`ExperimentResult`
    2. Call :meth:`aggregated_summary` to get mean ± stdev fitness across seeds
    3. Call :meth:`combined_history` to extract convergence histories for plotting
    4. Iterate over ``.runs`` to inspect per-seed details (metrics, errors, artifacts)

    **Attributes vs. Methods**:

    - ``canonical_summary`` : metrics from the first seed (quick reference)
    - ``aggregated_summary()`` : mean/median/stdev metrics across all seeds (recommended)
    - ``combined_history()`` : flattened per-generation history with seed labels
    - `.runs[n].history` : per-generation records for a specific seed

    Examples
    --------
    Access aggregated fitness metrics::

        result = composer.quick_run(
            fitness="sphere:dim=10",
            seeds=(42, 43, 44),
        )
        agg = result.aggregated_summary()
        # agg = {
        #   "best_fitness": {"mean": 0.5, "median": 0.48, "stdev": 0.05},
        #   "mean_fitness": {"mean": 2.3, ...},
        # }
        print(
            f"Best fitness: {agg['best_fitness']['mean']:.3f} "
            f"± {agg['best_fitness']['stdev']:.3f}"
        )

    Inspect per-seed runs::

        for i, run in enumerate(result.runs):
            print(f"Seed {run.seed}: status={run.status}, duration={run.duration_seconds}s")
            print(f"  Final best fitness: {run.metrics.get('best_fitness', 'N/A')}")
            # run.history is a list of dicts, one per generation

    Export convergence history to pandas::

        import pandas as pd
        history = result.combined_history(seed_field="seed_id")
        df = pd.DataFrame(history)
        print(df[['generation', 'best_fitness', 'seed_id']])
        # Rows can now be grouped by seed_id and plotted
    """

    name: str
    runs: List[RunResult]
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    schema_version: str = "0.1"

    def to_dict(self) -> Dict[str, Any]:
        return standard_json(
            {
                "name": self.name,
                "runs": [r.to_dict() for r in self.runs],
                "metadata": self.metadata,
                "created_at": self.created_at.isoformat(),
                "schema_version": self.schema_version,
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    def load_archive(self, seed_index: int = 0) -> Dict[str, np.ndarray]:
        """Load the exported QD archive for ``self.runs[seed_index]``."""
        return self.runs[seed_index].load_archive()

    def load_pareto(self, seed_index: int = 0) -> Dict[str, np.ndarray]:
        """Load the exported Pareto front for ``self.runs[seed_index]``."""
        return self.runs[seed_index].load_pareto()

    def load_archives(self) -> Dict[int, Dict[str, np.ndarray]]:
        """Load exported QD archives for all runs that produced one, keyed by seed."""
        return {run.seed: run.load_archive() for run in self.runs if "archive" in run.artifacts}

    def load_paretos(self) -> Dict[int, Dict[str, np.ndarray]]:
        """Load exported Pareto fronts for all runs that produced one, keyed by seed."""
        return {run.seed: run.load_pareto() for run in self.runs if "pareto" in run.artifacts}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentResult":
        d = dict(data)
        created = d.get("created_at")
        if isinstance(created, str):
            d["created_at"] = datetime.fromisoformat(created)
        elif created is None:
            d["created_at"] = datetime.now(timezone.utc)
        runs = [RunResult.from_dict(r) for r in d.get("runs", [])]
        return cls(
            name=d["name"],
            runs=runs,
            metadata=d.get("metadata", {}),
            created_at=d["created_at"],
            schema_version=d.get("schema_version", "0.1"),
        )

    def combined_history(self, seed_field: str = "seed") -> List[Dict[str, Any]]:
        """Flatten all run histories into a single list with seed labels.

        Concatenates every generation record from every seed into one list,
        adding a seed identifier to each row. Useful for exporting to pandas,
        CSV, or custom plotting libraries.

        Parameters
        ----------
        seed_field : str, optional
            Name of the key to add to each row (default: ``"seed"``).
            The value is ``run.seed`` from the originating :class:`RunResult`.

        Returns
        -------
        List[Dict[str, Any]]
            Flattened history with one dict per generation-per-seed.
            Each dict includes original history keys plus the seed identifier.

        Examples
        --------
        Export to pandas DataFrame::

            import pandas as pd
            history = result.combined_history()
            df = pd.DataFrame(history)
            # Columns: 'generation', 'best_fitness', 'seed', ...
            per_seed = df.groupby('seed')['best_fitness'].apply(list)

        Write to CSV::

            import csv
            history = result.combined_history(seed_field="run_seed")
            with open("convergence.csv", "w") as f:
                writer = csv.DictWriter(f, fieldnames=history[0].keys())
                writer.writeheader()
                writer.writerows(history)
        """
        rows: List[Dict[str, Any]] = []
        for run in self.runs:
            for row in run.history:
                combined = {**row, seed_field: run.seed}
                rows.append(combined)
        return rows

    @property
    def canonical_summary(self) -> Dict[str, Any]:
        if not self.runs:
            return {}
        return self.runs[0].metrics

    def aggregated_summary(self, optimum: Optional[float] = None) -> Dict[str, Dict[str, float]]:
        """Compute aggregated statistics for each metric across all seeds.

        This is the primary method for summarizing multi-seed experimental
        results. For each numeric metric (e.g., best_fitness, mean_fitness),
        computes mean, median, and standard deviation across all runs.
        Non-numeric values are silently ignored.

        Returns
        -------
        Dict[str, Dict[str, float]]
            Mapping of metric name to statistics dict. Each statistics dict
            contains:

            - ``"mean"`` : arithmetic mean across seeds
            - ``"median"`` : median value across seeds
            - ``"stdev"`` : standard deviation (0.0 if only one seed)

        Notes
        -----
        Only numeric metric values are included. String or object-valued
        metrics are silently skipped.

        If only one seed was run, the standard deviation is 0.0 (by
        definition). For robust statistics, use at least 3 seeds.

        Examples
        --------
        Inspect fitness statistics::

            result = composer.quick_run(..., seeds=(42, 43, 44))
            agg = result.aggregated_summary()
            # Returns: {
            #   'best_fitness': {'mean': 0.123, 'median': 0.110, 'stdev': 0.045},
            #   'mean_fitness': {'mean': 2.345, 'median': 2.310, 'stdev': 0.120},
            # }

        Report results::

            agg = result.aggregated_summary()
            for metric, stats in agg.items():
                mean_val = stats['mean']
                std_val = stats['stdev']
                print(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")
        """
        from ..core.timing_records import timing_values

        try:
            execution_values, _ = timing_values(self.runs)
        except ValueError:
            execution_values = None
        # Collect numeric metrics across runs
        agg: Dict[str, List[float]] = {}
        for run_index, r in enumerate(self.runs):
            virtual_metrics = dict(r.metrics)
            if r.duration_seconds is not None and "duration_seconds" not in virtual_metrics:
                virtual_metrics["duration_seconds"] = r.duration_seconds
            if r.timings:
                for tk, tv in r.timings.items():
                    virtual_metrics.setdefault(f"time_{tk}", tv)

            from ..core.timing_records import ALIASES

            for k, v in virtual_metrics.items():
                if k in ALIASES or k.startswith("time_"):
                    if k != "time_execution":
                        continue
                    if execution_values is None:
                        continue
                    v = execution_values[run_index]
                try:
                    val = float(v)
                except Exception:
                    continue
                if optimum is not None and "fitness" in k:
                    val = abs(val - optimum)
                agg.setdefault(k, []).append(val)

        summary: Dict[str, Dict[str, Any]] = {}
        for k, vals in agg.items():
            if not vals:
                continue
            arr = np.array(vals, dtype=np.float64)
            mean = float(np.mean(arr))
            med = float(np.median(arr))
            stdev = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

            ci_lower = mean
            ci_upper = mean
            ci_margin = 0.0
            if len(vals) > 1 and sp_stats is not None:
                sem = stdev / math.sqrt(len(vals))
                ci_margin = sp_stats.t.ppf(0.975, df=len(vals) - 1) * sem
                ci_lower = mean - ci_margin
                ci_upper = mean + ci_margin

            summary[k] = {
                "count": len(vals),
                "estimator": "median_across_seeds"
                if k == "time_execution"
                else "mean_across_seeds",
                "phase": "prepared_first_execution" if k == "time_execution" else None,
                "mean": mean,
                "median": med,
                "stdev": stdev,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "ci_margin": ci_margin,
            }
        return summary

    def gap_summary(self) -> Dict[str, float]:
        """Convenience summary for the final gap-to-optimum metric.

        This returns the aggregated statistics for ``gap_to_optimum`` when the
        metric is present in one or more run summaries; otherwise it returns an
        empty dictionary.
        """
        return self.aggregated_summary().get("gap_to_optimum", {})


# ---------------------------------------------------------------------------
# ComparisonResult — aligned multi-pipeline results
# ---------------------------------------------------------------------------


@dataclass
class ComparisonResult:
    """Aligned results from multiple algorithm pipelines for direct comparison.

    Returned by :meth:`Composer.compare` and :meth:`Composer.from_toml`, a
    :class:`ComparisonResult` contains multiple :class:`ExperimentResult`
    objects (one per algorithm variant), with convenient methods to summarize,
    visualize, and statistically compare the pipelines.

    Attributes
    ----------
    pipelines : Dict[str, ExperimentResult]
        Mapping of pipeline name (str) to its full :class:`ExperimentResult`.
        Each pipeline contains multi-seed runs and aggregation methods.
    shared_config : Dict[str, Any]
        Configuration parameters that were applied to all pipelines
        (passed as ``**shared_kwargs`` to :meth:`Composer.compare`).
    initial_population : optional
        Shared initial population array, if ``shared_initial_population=True``
        was set during construction. If ``None``, each pipeline initialized
        with its own random population.
    negate_map : Dict[str, bool]
        Per-pipeline fitness sign-flip flag. When ``True``, fitness values
        are negated before display so all pipelines use "lower is better"
        convention (e.g., for Evosax which uses positive fitness values).

    Notes
    -----
    **Typical Workflow**:

    1. Call :meth:`Composer.compare(...) <Composer.compare>` -> returns :class:`ComparisonResult`
    2. Call :meth:`summary_table` to get a dataframe-ready dict of aggregated metrics
    3. Call :meth:`plot_convergence` for matplotlib visualization
    4. Iterate over ``.pipelines.items()`` to access individual :class:`ExperimentResult`

    **Backend Normalization**:

    The ``negate_map`` is automatically populated by :meth:`Composer.compare`
    based on the backend used per pipeline (``"malthusjax"`` vs ``"evosax"``).
    Users typically don't need to set this manually; it's applied transparently
    in :meth:`summary_table` and :meth:`plot_convergence`.

    Examples
    --------
    Compare two algorithms::

        comparison = composer.compare(
            pipelines={
                "GA+Blend": dict(crossover="blend:alpha=0.5"),
                "GA+SBX": dict(crossover="simulated_binary:eta=20"),
            },
            fitness="sphere:dim=10",
            pop_size=50,
            generations=200,
            seeds=(42, 43, 44),
        )

    Extract summary statistics::

        table = comparison.summary_table()
        # table = {
        #   "GA+Blend": {"best_fitness": 0.123, "mean_fitness": 2.345},
        #   "GA+SBX": {"best_fitness": 0.089, "mean_fitness": 1.987},
        # }
        for pipeline_name, metrics in table.items():
            print(f"{pipeline_name}: best={metrics['best_fitness']:.4f}")

    Visualize convergence::

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for seed_idx, ax in enumerate(axes):
            comparison.plot_convergence(seed_index=seed_idx, ax=ax)
            ax.set_title(f"Seed {seed_idx + 1}")
        plt.tight_layout()
        plt.show()
    """

    pipelines: Dict[str, ExperimentResult]
    shared_config: Dict[str, Any] = field(default_factory=dict)
    initial_population: Optional[Any] = field(default=None, repr=False)
    negate_map: Dict[str, bool] = field(default_factory=dict)
    """Per-pipeline sign-flip flag.

    When ``True`` for a pipeline, fitness values are **negated** before
    display so that all pipelines share a unified "lower is better"
    convention (more negative is better).

    This is typically used for pipelines where the raw reported fitness is
    a standard minimisation value (lower is better) but stored as a positive
    quantity (e.g., evosax "fitness" values).  The flag is usually set by
    :meth:`Composer.compare` based on the backend in use.
    """

    # -- internal helper ---------------------------------------------------

    _FITNESS_KEYS = frozenset(
        {"best_fitness", "mean_fitness", "fitness_auc", "first_generation_best_fitness"}
    )

    def _sign(self, pipeline_name: str) -> float:
        """Return ``-1.0`` if *pipeline_name* should be negated, else ``1.0``."""
        return -1.0 if self.negate_map.get(pipeline_name, False) else 1.0

    # -- Convenience accessors --------------------------------------------

    @property
    def names(self) -> List[str]:
        """Pipeline names in insertion order."""
        return list(self.pipelines.keys())

    def summary_table(
        self, latex: bool = False, optimum: Optional[float] = None
    ) -> Union[Dict[str, Dict[str, float]], str]:
        """Compute per-pipeline aggregated metrics across all seeds.

        This is the main method for comparing algorithm performance. Returns
        one row per pipeline, with columns for each metric (best_fitness,
        mean_fitness, etc.). Fitness values are automatically sign-normalized
        so that all pipelines use "lower is better" convention (controlled by
        :attr:`negate_map`).

        Parameters
        ----------
        latex : bool, optional
            If ``True``, return the result as a LaTeX table string.
            Otherwise, return the normal dictionary form.
            Default: ``False``.

        Returns
        -------
        Dict[str, Dict[str, float]] or str
            Either the aggregated metrics mapping or a LaTeX formatted table.

        Notes
        -----
        The result is suitable for pandas DataFrame construction::

            import pandas as pd
            table = comparison.summary_table()
            df = pd.DataFrame(table).T  # Transpose to get pipelines as rows

        Examples
        --------
        View aggregated performance::

            table = comparison.summary_table()
            # table = {
            #   "GA+Blend": {"best_fitness": 0.123, "mean_fitness": 2.34},
            #   "GA+SBX": {"best_fitness": 0.089, "mean_fitness": 1.98},
            #   "Evosax CMA-ES": {"best_fitness": 0.045, "mean_fitness": 1.23},
            # }

        Convert to pandas for ranking::

            import pandas as pd
            table = comparison.summary_table()
            df = pd.DataFrame(table).T
            df = df.sort_values("best_fitness")  # Rank by fitness
            print(df)

        Get a LaTeX table::

            latex_code = comparison.summary_table(latex=True)
            print(latex_code)
        """
        from ..core.timing_records import timing_values

        contracts: list[Any] = []
        for exp in self.pipelines.values():
            try:
                contracts.append(timing_values(exp.runs)[1])
            except ValueError:
                contracts.append(None)
        comparable_timing = (
            bool(contracts)
            and contracts[0] is not None
            and all(c == contracts[0] for c in contracts)
        )
        table: Dict[str, Dict[str, Any]] = {}
        for name, exp in self.pipelines.items():
            agg = exp.aggregated_summary(optimum=optimum)
            s = self._sign(name)
            # Flatten to the mean; negate fitness keys if needed
            table_row = {}
            for k, v in agg.items():
                if k == "time_execution" and not comparable_timing:
                    continue
                mean_val = (
                    v["mean"] * s if k in self._FITNESS_KEYS and optimum is None else v["mean"]
                )
                if k == "time_execution":
                    mean_val = v["median"]
                table_row[k] = {
                    "mean": mean_val,
                    "median": v.get("median"),
                    "count": v.get("count"),
                    "estimator": v.get("estimator"),
                    "phase": v.get("phase"),
                    "ci_margin": 0.0 if k == "time_execution" else v.get("ci_margin", 0.0),
                    "ci_lower": mean_val if k == "time_execution" else v.get("ci_lower", mean_val),
                    "ci_upper": mean_val if k == "time_execution" else v.get("ci_upper", mean_val),
                }
            table[name] = table_row

        if not latex:
            return table

        def _latex_escape(value: str) -> str:
            return (
                value.replace("\\", "\\textbackslash{}")
                .replace("%", "\\%")
                .replace("$", "\\$")
                .replace("#", "\\#")
                .replace("_", "\\_")
                .replace("{", "\\{")
                .replace("}", "\\}")
                .replace("&", "\\&")
                .replace("~", "\\textasciitilde{}")
                .replace("^", "\\textasciicircum{}")
            )

        metric_names = []
        for metrics in table.values():
            for key in metrics.keys():
                if key not in metric_names:
                    metric_names.append(key)

        header_cols = ["Pipeline"] + metric_names
        lines = ["\\begin{tabular}{l" + "r" * len(metric_names) + "}", "\\hline"]
        lines.append(" & ".join(_latex_escape(col) for col in header_cols) + r" \\")
        lines.append("\\hline")

        for pipeline_name, metrics in table.items():
            row = [_latex_escape(pipeline_name)]
            for metric in metric_names:
                val = metrics.get(metric)
                if val is None:
                    row.append("NaN")
                    continue

                # If the metric is a dict (like from our new summary_table), try to format it
                if isinstance(val, dict) and "mean" in val:
                    mean_val = val["mean"]
                    margin = val.get("ci_margin", 0.0)
                    if margin > 0.0:
                        row.append(f"{mean_val:.4g} $\\pm$ {margin:.4g}")
                    else:
                        row.append(f"{mean_val:.4g}")
                else:
                    try:
                        row.append(f"{float(val):.6g}")
                    except (ValueError, TypeError):
                        row.append("NaN")
            lines.append(" & ".join(row) + r" \\")

        lines.append("\\hline")
        lines.append("\\end{tabular}")
        return "\n".join(lines)

    def normalized_runs(self, pipeline_name: str) -> List[RunResult]:
        """Return per-seed runs with sign-normalized fitness metrics.

        When comparing pipelines from different backends, raw run metrics may
        use different sign conventions for minimization or maximization.
        This helper returns a copy of the selected pipeline's runs where all
        fitness-related metrics and history entries are normalized according
        to the comparison's ``negate_map``.
        """
        if pipeline_name not in self.pipelines:
            raise KeyError(f"Unknown pipeline '{pipeline_name}'")

        sign = self._sign(pipeline_name)
        if sign == 1.0:
            return self.pipelines[pipeline_name].runs

        normalized_runs: List[RunResult] = []
        for run in self.pipelines[pipeline_name].runs:
            normalized_metrics = {
                k: (v * sign if k in self._FITNESS_KEYS else v) for k, v in run.metrics.items()
            }
            normalized_history = [
                {k: (v * sign if k in self._FITNESS_KEYS else v) for k, v in row.items()}
                for row in run.history
            ]
            normalized_runs.append(
                RunResult(
                    seed=run.seed,
                    status=run.status,
                    metrics=normalized_metrics,
                    history=normalized_history,
                    artifacts=run.artifacts,
                    solution=run.solution,
                    initialization=run.initialization,
                    output_status=run.output_status,
                    unavailable_metrics=run.unavailable_metrics,
                    duration_seconds=run.duration_seconds,
                    timings=run.timings,
                    timing_metadata=run.timing_metadata,
                    metric_metadata=run.metric_metadata,
                    timing_record=run.timing_record,
                    error=run.error,
                    created_at=run.created_at,
                )
            )

        return normalized_runs

    def statistical_speedup(
        self, base_pipeline: str, target_pipeline: str, conf_level: float = 0.95
    ) -> Dict[str, float]:
        """Compute paired speedup (Base / Target) across seeds with confidence intervals."""
        if sp_stats is None:
            raise ImportError("scipy is required for statistical tests.")

        base_exp = self.pipelines[base_pipeline]
        target_exp = self.pipelines[target_pipeline]

        from ..core.timing_records import timing_values

        timing_values(base_exp.runs)
        timing_values(target_exp.runs)
        base_runs = {r.seed: r for r in base_exp.runs}
        target_runs = {r.seed: r for r in target_exp.runs}
        if set(base_runs) != set(target_runs):
            raise ValueError("Speedup requires identical seed sets")
        from ..core.timing_records import paired_timing_summary

        summary = paired_timing_summary(base_exp.runs, [target_runs[r.seed] for r in base_exp.runs])
        if summary["status"] != "valid":
            raise ValueError(summary["reason"])
        speedups = [b / t for b, t in zip(summary["left_values"], summary["right_values"])]

        n = len(speedups)
        mean_speedup = statistics.mean(speedups)
        stdev = statistics.stdev(speedups) if n > 1 else 0.0

        ci_margin = 0.0
        if n > 1:
            sem = stdev / math.sqrt(n)
            alpha = 1.0 - conf_level
            ci_margin = sp_stats.t.ppf(1 - alpha / 2, df=n - 1) * sem

        return {
            "mean_speedup": mean_speedup,
            "ci_lower": mean_speedup - ci_margin,
            "ci_upper": mean_speedup + ci_margin,
            "stdev": stdev,
            "n_samples": n,
        }

    def statistical_fitness_delta(
        self,
        base_pipeline: str,
        target_pipeline: str,
        metric_key: str = "best_fitness",
        conf_level: float = 0.95,
        optimum: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute paired fitness delta (Target - Base) across seeds with confidence intervals."""
        if sp_stats is None:
            raise ImportError("scipy is required for statistical tests.")

        base_runs = {
            r.seed: r for r in self.normalized_runs(base_pipeline) if metric_key in r.metrics
        }
        target_runs = {
            r.seed: r for r in self.normalized_runs(target_pipeline) if metric_key in r.metrics
        }

        common_seeds = set(base_runs.keys()).intersection(target_runs.keys())
        if not common_seeds:
            raise ValueError(f"No common seeds with metric '{metric_key}' found.")
        deltas = []
        for seed in common_seeds:
            b_val = float(base_runs[seed].metrics[metric_key])
            t_val = float(target_runs[seed].metrics[metric_key])
            if optimum is not None:
                b_val = abs(b_val - optimum)
                t_val = abs(t_val - optimum)

            deltas.append(t_val - b_val)

        n = len(deltas)
        mean_delta = statistics.mean(deltas)
        stdev = statistics.stdev(deltas) if n > 1 else 0.0

        ci_margin = 0.0
        if n > 1:
            sem = stdev / math.sqrt(n)
            alpha = 1.0 - conf_level
            ci_margin = sp_stats.t.ppf(1 - alpha / 2, df=n - 1) * sem

        return {
            "mean_delta": mean_delta,
            "ci_lower": mean_delta - ci_margin,
            "ci_upper": mean_delta + ci_margin,
            "stdev": stdev,
            "n_samples": n,
        }

    def timing_data(self, timing_key: str = "execution") -> Dict[str, List[float]]:
        """Collect timing values for each pipeline across all seeds.

        Parameters
        ----------
        timing_key : str, optional
            Declared execution phase (or its explicit ``execution`` alias).
            Legacy, unavailable, mixed, and mismatched records raise ValueError.
            Runner wall time and warmup are retained as descriptive raw phases.

        Returns
        -------
        Dict[str, List[float]]
            Mapping of pipeline name to a list of timing values.
        """
        from ..core.timing_records import timing_values

        data = {}
        contract = None
        for name, exp in self.pipelines.items():
            values, current = timing_values(exp.runs, timing_key)
            if contract is not None and current != contract:
                raise ValueError("Incompatible pipeline timing contracts")
            contract = current
            data[name] = values
        return data

    def plot_timing_boxplot(
        self,
        timing_key: str = "execution",
        ax: Any = None,
        title: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Draw a per-pipeline boxplot for timing values.

        Parameters
        ----------
        timing_key : str, optional
            Timing channel to plot. ``"duration_seconds"`` uses the per-run
            wall-clock runtime. Other values may come from the
            per-run ``RunResult.timings`` dictionary.
            Default: ``"duration_seconds"``.

        ax : matplotlib.axes.Axes, optional
            Axis to draw on. If ``None``, a new figure and axis pair is created.

        title : str, optional
            Plot title. If ``None``, defaults to ``"Timing boxplot"``.

        save_path : str or pathlib.Path, optional
            If provided, save the generated figure to this path.
            The parent directory will be created if it does not exist.

        Returns
        -------
        matplotlib.axes.Axes
            The axis containing the boxplot.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot_timing_boxplot(). "
                "Install it with: pip install matplotlib"
            ) from e

        data = self.timing_data(timing_key=timing_key)
        labels: List[str] = []
        values: List[List[float]] = []
        for name, timings in data.items():
            if timings:
                labels.append(name)
                values.append(timings)

        if not values:
            raise ValueError(f"No timing values available for timing_key='{timing_key}'")

        fig: Figure | None = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.5), 5))
        else:
            fig = getattr(ax, "figure", None)

        try:
            ax.boxplot(values, tick_labels=labels, patch_artist=True)
        except TypeError:
            ax.boxplot(values, labels=labels, patch_artist=True)
        ax.set_title(title or "Timing boxplot")
        ax.set_ylabel(f"{timing_key} (seconds)")
        ax.set_xlabel("Pipeline")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(True, axis="y", alpha=0.3)

        if save_path is not None and fig is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight", dpi=300)

        return ax

    def final_metric_data(
        self, metric_key: str = "best_fitness", optimum: Optional[float] = None
    ) -> Dict[str, List[float]]:
        """Collect final metric values for each pipeline across all seeds.

        Parameters
        ----------
        metric_key : str, optional
            Metric value to gather from each run's ``RunResult.metrics``.
            Default: ``"best_fitness"``.

        Returns
        -------
        Dict[str, List[float]]
            Mapping of pipeline name to a list of final metric values.
            Values are sign-normalized for pipelines marked in
            ``negate_map``.
        """
        from ..core.timing_records import ALIASES

        if metric_key in ALIASES:
            return self.timing_data(metric_key)
        data: Dict[str, List[float]] = {}
        for name, exp in self.pipelines.items():
            values: List[float] = []
            sign = self._sign(name) if metric_key in self._FITNESS_KEYS else 1.0

            # Preserve chronological display order without excluding observations.
            sorted_runs = sorted(exp.runs, key=lambda r: r.created_at)

            for run in sorted_runs:
                raw_val = None
                if metric_key == "duration_seconds":
                    raw_val = run.duration_seconds
                elif run.timings and metric_key in run.timings:
                    raw_val = run.timings[metric_key]
                elif metric_key in run.metrics:
                    raw_val = run.metrics[metric_key]

                if raw_val is None:
                    continue

                try:
                    value = float(raw_val)
                except (TypeError, ValueError):
                    continue
                if optimum is not None and metric_key in self._FITNESS_KEYS:
                    value = abs(value - optimum)
                else:
                    value = value * sign
                values.append(value)

            data[name] = values
        return data

    def plot_final_metric_boxplot(
        self,
        metric_key: str = "best_fitness",
        optimum: Optional[float] = None,
        ax: Any = None,
        title: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Draw a per-pipeline boxplot for final run metric values.

        Parameters
        ----------
        metric_key : str, optional
            Metric to plot from the final results of each run. By default,
            ``"best_fitness"`` is used.

        ax : matplotlib.axes.Axes, optional
            Axis to draw on. If ``None``, a new figure and axis pair is created.

        title : str, optional
            Plot title. If ``None``, defaults to
            ``"Final {metric_key} distribution"``.

        save_path : str or pathlib.Path, optional
            If provided, save the generated figure to this path.
            The parent directory will be created if it does not exist.

        Returns
        -------
        matplotlib.axes.Axes
            The axis containing the boxplot.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot_final_metric_boxplot(). "
                "Install it with: pip install matplotlib"
            ) from e

        data = self.final_metric_data(metric_key=metric_key, optimum=optimum)
        labels: List[str] = []
        values: List[List[float]] = []
        for name, metric_vals in data.items():
            if metric_vals:
                labels.append(name)
                values.append(metric_vals)

        if not values:
            raise ValueError(f"No metric values available for metric_key='{metric_key}'")

        fig: Figure | None = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.5), 5))
        else:
            fig = getattr(ax, "figure", None)

        try:
            ax.boxplot(values, tick_labels=labels, patch_artist=True)
        except TypeError:
            ax.boxplot(values, labels=labels, patch_artist=True)

        ax.set_title(title or f"Final {metric_key} distribution")
        ax.set_ylabel(metric_key.replace("_", " ").title())
        ax.set_xlabel("Pipeline")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(True, axis="y", alpha=0.3)

        if save_path is not None and fig is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight", dpi=300)

        return ax

    def convergence_data(
        self,
        seed_index: int = 0,
        optimum: Optional[float] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Extract per-pipeline convergence histories for a single seed.

        Returns generation-by-generation records for the chosen seed across
        all pipelines. Fitness values are automatically sign-normalized
        (controlled by :attr:`negate_map`). Useful for custom plotting or
        statistical analysis beyond built-in :meth:`plot_convergence`.

        Parameters
        ----------
        seed_index : int, optional
            Which seed's history to use (0-indexed). If ``seed_index`` exceeds
            the number of available seeds for a pipeline, that pipeline receives
            an empty list.
            Default: 0 (first seed).

        Returns
        -------
        Dict[str, List[Dict[str, Any]]]
            Mapping of pipeline name -> list of generation dicts.
            Each dict in the list contains:

            - ``"generation"`` : generation number (0, 1, 2, ...)
            - ``"best_fitness"`` : best fitness in population (sign-normalized)
            - ``"mean_fitness"`` : mean population fitness
            - (any other per-generation metrics)

            Fitness values are already sign-normalized (via :attr:`negate_map`).

        Notes
        -----
        Use ``seed_index`` to extract convergence curves for different seeds.
        For example, plot seed 0, 1, 2 separately to inspect variance across
        random initializations.

        Examples
        --------
        Extract and plot custom graph::

            import matplotlib.pyplot as plt
            data = comparison.convergence_data(seed_index=0)
            for pipeline_name, history in data.items():
                gens = [h["generation"] for h in history]
                fitness = [h["best_fitness"] for h in history]
                plt.plot(gens, fitness, label=pipeline_name)
            plt.xlabel("Generation")
            plt.ylabel("Best Fitness")
            plt.legend()
            plt.show()

        Export to pandas for analysis::

            import pandas as pd
            data = comparison.convergence_data(seed_index=0)
            for pipeline_name, history in data.items():
                df = pd.DataFrame(history)
                print(f"{pipeline_name} convergence:")
                print(df[["generation", "best_fitness"]].head(10))
        """
        data: Dict[str, List[Dict[str, Any]]] = {}
        for name, exp in self.pipelines.items():
            if seed_index < len(exp.runs):
                raw = exp.runs[seed_index].history
                s = self._sign(name)
                data[name] = []
                for row in raw:
                    new_row = dict(row)
                    for k, v in new_row.items():
                        if k in self._FITNESS_KEYS:
                            if optimum is not None:
                                new_row[k] = abs(v - optimum)
                            else:
                                new_row[k] = v * s
                    data[name].append(new_row)
            else:
                data[name] = []
        return data

    def plot_convergence(
        self,
        seed_index: Union[int, List[int]] = 0,
        ax: Any = None,
        title: Optional[str] = None,
        negate: Optional[Dict[str, bool]] = None,
        save_path: Optional[Union[str, Path]] = None,
        optimum: Optional[float] = None,
    ) -> Any:
        """Visualize convergence of all pipelines on a matplotlib axis.

        Creates an overlaid line plot with one curve per pipeline, showing
        best fitness vs. generation for the selected seed. Fitness values are
        automatically sign-normalized (via :attr:`negate_map`) so that all
        pipelines use "lower is better" convention.

        Parameters
        ----------
        seed_index : int or list[int], optional
            Which seed(s) convergence history to plot.
            If an integer, draws a single plot. If a list, draws a subplot for
            each seed in the list and returns a sequence of axes.
            Use ``seed_index=0, 1, 2, ...`` to inspect robustness across
            different random initializations.
            Default: 0 (first seed).

        ax : matplotlib.axes.Axes or sequence of Axes, optional
            Matplotlib axis or axes to draw on. If ``None``, new figure and
            axis/axes are created. When ``seed_index`` is a list, ``ax`` must
            be an iterable of axes with the same length as the seed list.
            Default: ``None``.

        title : str, optional
            Plot title. If ``None``, defaults to ``"Convergence comparison"``.
            When plotting multiple seeds, the seed number is appended to each
            subplot title.
            Default: ``None``.

        negate : Dict[str, bool], optional
            Additional per-pipeline sign-flip after automatic normalization.
            Use this to switch between "lower is better" and "higher is better"
            display. Example: ``negate={"Pipeline A": True}`` flips only
            "Pipeline A"'s curve.
            Default: ``None`` (no additional flips).

        save_path : str or pathlib.Path, optional
            If provided, save the generated figure to this path.
            The parent directory will be created if it does not exist.

        Returns
        -------
        matplotlib.axes.Axes or list[matplotlib.axes.Axes]
            The matplotlib axis object or list of axis objects for multiple
            seed plots.

        Raises
        ------
        ImportError
            If matplotlib is not installed.

        Notes
        -----
        **Line Style**:
        Each pipeline gets a different color (matplotlib auto-cycling).
        Lines are 2 points wide for visibility.
        Grid is enabled with alpha=0.3 for readability.

        **Sign Normalization**:
        Fitness values are automatically negated (if ``negate_map[pipeline]``)
        so that all pipelines use "lower is better". The sign map is set by
        :meth:`Composer.compare` and :meth:`Composer.from_toml` based on backend
        conventions.

        **Multiple Seeds**:
        Call with different ``seed_index`` values to create a multi-panel
        figure showing robustness across seeds.

        Examples
        --------
        Simple convergence comparison::

            comparison = composer.compare(
                pipelines={
                    "GA+Blend": {...},
                    "GA+SBX": {...},
                },
                ...
            )
            comparison.plot_convergence(seed_index=0)
            # Shows overlaid curves for both pipelines

        Multi-panel figure (one per seed)::

            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for seed_idx, ax in enumerate(axes):
                comparison.plot_convergence(seed_index=seed_idx, ax=ax)
                ax.set_title(f"Seed {seed_idx}")
            plt.tight_layout()
            plt.show()

        Customize plot::

            ax = comparison.plot_convergence(
                seed_index=0,
                title="GA Benchmark on Sphere Function",
            )
            ax.set_ylim(bottom=0)  # Force y-axis to start at 0
            ax.set_yscale("log")    # Log scale for faster-converging algorithms
            plt.show()

        Switch to "higher is better" display (for maximization)::

            # After automatic normalization, flip all curves
            ax = comparison.plot_convergence(
                seed_index=0,
                negate={name: True for name in comparison.names},
            )
            ax.set_ylabel("Best Fitness (higher is better)")
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot_convergence(). "
                "Install it with: pip install matplotlib"
            ) from e

        if isinstance(seed_index, (list, tuple)):
            seed_list = list(seed_index)
            fig_obj = None
            if ax is None:
                fig, axes_array = plt.subplots(
                    1,
                    len(seed_list),
                    figsize=(5 * len(seed_list), 4),
                    squeeze=False,
                )
                axes: list[Any] = list(axes_array[0])
                fig_obj = fig
            elif hasattr(ax, "__iter__") and not isinstance(ax, (str, bytes)):
                axes = list(ax)
                if len(axes) != len(seed_list):
                    raise ValueError(
                        "When seed_index is a list, ax must contain one axis per seed."
                    )
                fig_obj = getattr(axes[0], "figure", None)
            else:
                raise ValueError("When seed_index is a list, ax must be an iterable of axes.")

            for subplot_ax, seed in zip(axes, seed_list):
                subplot_title = f"{title} (seed {seed})" if title is not None else f"Seed {seed}"
                self.plot_convergence(
                    seed, ax=subplot_ax, title=subplot_title, negate=negate, optimum=optimum
                )

            if save_path is not None and fig_obj is not None:
                out_path = Path(save_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fig_obj.savefig(out_path, bbox_inches="tight")
            return axes

        if ax is None:
            fig_single, ax = plt.subplots(figsize=(8, 4))
        else:
            pass

        extra_negate = negate or {}
        conv = self.convergence_data(seed_index, optimum=optimum)  # already sign-normalised or gap

        for name, history in conv.items():
            if not history:
                continue
            gens = [h["generation"] for h in history]
            best = [h["best_fitness"] for h in history]
            if extra_negate.get(name, False):
                best = [-b for b in best]
            ax.plot(gens, best, label=name, linewidth=2)

        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Fitness")
        ax.set_title(title or "Convergence comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path is not None and "fig_single" in locals():
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig_single.savefig(out_path, bbox_inches="tight")
        return ax

    def plot_boxplots(
        self,
        metric_key: str = "best_fitness",
        ax: Any = None,
        title: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = None,
        optimum: Optional[float] = None,
    ) -> Any:
        """Visualize the distribution of final metrics as side-by-side boxplots.

        Parameters
        ----------
        metric_key : str, optional
            The metric to plot. Default: ``"best_fitness"``.
        ax : matplotlib.axes.Axes, optional
            An existing matplotlib axes to plot on.
        title : str, optional
            Custom title for the plot.
        save_path : str or Path, optional
            If provided, saves the plot to this location.

        Returns
        -------
        matplotlib.axes.Axes
            The axes containing the plot.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot_boxplots(). "
                "Install it with: pip install matplotlib"
            ) from e

        fig = getattr(ax, "figure", None)
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 4))

        data = self.final_metric_data(metric_key=metric_key, optimum=optimum)

        # Sort by median for better visualization
        names = list(data.keys())
        # Provide fallback if empty
        if not names:
            return ax

        values = [data[name] for name in names]

        bplot = ax.boxplot(values, patch_artist=True, tick_labels=names)

        # Add colors if possible
        colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]
        for i, patch in enumerate(bplot["boxes"]):
            patch.set_facecolor(colors[i % len(colors)])
            patch.set_alpha(0.7)

        for median in bplot["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        ax.set_title(title or f"{metric_key} Distribution Over Seeds")
        ax.set_ylabel(metric_key)
        ax.grid(True, alpha=0.3, axis="y")

        if save_path is not None and fig is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight")
        return ax


class MetaComparison:
    """Aggregate suite for comparing multiple experiments natively."""

    def __init__(self, comparisons: Dict[str, ComparisonResult]):
        self.comparisons = comparisons

    def plot_convergence_grid(
        self, save_path: Optional[Union[str, Path]] = None, **kwargs: Any
    ) -> Any:
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required. Install it with: pip install matplotlib"
            ) from e

        n = len(self.comparisons)
        if n == 0:
            return None

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]

        for ax, (exp_name, comp) in zip(axes, self.comparisons.items()):
            comp.plot_convergence(ax=ax, title=exp_name, **kwargs)
            # Handle sphere log scaling if needed or keep default behavior

        fig.suptitle("Convergence Parity Suite", fontsize=16, y=1.05)
        plt.tight_layout()
        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight")
        return axes

    def plot_boxplot_grid(
        self,
        save_path: Optional[Union[str, Path]] = None,
        metric_key: str = "best_fitness",
        **kwargs: Any,
    ) -> Any:
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError("matplotlib is required.") from e

        n = len(self.comparisons)
        if n == 0:
            return None

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]

        for ax, (exp_name, comp) in zip(axes, self.comparisons.items()):
            comp.plot_boxplots(metric_key=metric_key, ax=ax, title=exp_name, **kwargs)

        fig.suptitle(f"{metric_key.capitalize()} Distribution Suite", fontsize=16, y=1.05)
        plt.tight_layout()
        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight")
        return axes

    def summary_table(self) -> Dict[str, Any]:
        result = {}
        for exp_name, comp in self.comparisons.items():
            result[exp_name] = comp.summary_table()
        return result
