"""Universal `@adapter` decorator for wrapping external evolutionary frameworks."""

from typing import Any, Callable, Dict, Optional, Sequence

from malthusjax.composer.adapters.base import UniversalAdapterEngine


def adapter(
    framework: str,
    state_mapping: Dict[str, str],
    eval_translators: Dict[str, Callable[..., Any]],
    metrics_catalog: list[Any],
    backend_maximizes: bool = False,
) -> Callable[..., Any]:
    """Decorator to generate a UniversalAdapterEngine subclass dynamically.

    Args:
        framework: Name of the framework (e.g., "evosax", "qdax").
        state_mapping: Dict[str, Any] mapping "init" and "step" keys to the actual framework method names.
        eval_translators: Dict[str, Any] mapping EvalMode constants ("native", "malthusjax") to callables
            that handle fitness evaluation for that framework.
        metrics_catalog: List[MetricSpec] defining the metrics supported by this adapter.
    """

    def decorator(cls: type) -> type:
        class AdaptedEngine(cls):  # type: ignore[misc]
            def __init__(
                self,
                strategy: Any,
                params: Any,
                pop_size: int,
                num_generations: int,
                problem: Optional[Any] = None,
                problem_state: Optional[Any] = None,
                maximize: bool = False,
                initial_population: Any = None,
                eval_mode: str = "native",
                evaluator: Optional[Any] = None,
                history_metrics: Optional[Sequence[str]] = None,
                use_python_loop: bool = False,
                **kwargs: Any,
            ) -> None:
                super().__init__()

                # Save extra args as attributes for the init/step hooks
                self.strategy = strategy
                self.params = params
                self.pop_size = pop_size
                self.num_generations = num_generations
                self.problem = problem
                self.problem_state = problem_state
                self.maximize = maximize
                self.initial_population = initial_population
                self.eval_mode = eval_mode
                self.evaluator = evaluator
                self.history_metrics = history_metrics
                self.use_python_loop = use_python_loop
                for k, v in kwargs.items():
                    setattr(self, k, v)

                # Retrieve bridging methods via state_mapping (defaulting to _adapter_init/_step)
                init_name = state_mapping.get("init", "_adapter_init")
                init_fn = getattr(self, init_name, None)
                if init_fn is None:
                    raise NotImplementedError(f"Class {cls.__name__} must implement {init_name}")

                step_name = state_mapping.get("step", "_adapter_step")
                step_fn = getattr(self, step_name, None)
                if step_fn is None:
                    raise NotImplementedError(f"Class {cls.__name__} must implement {step_name}")

                eval_translator = eval_translators.get(eval_mode)
                if eval_translator is None:
                    raise ValueError(f"EvalMode '{eval_mode}' is not supported by {cls.__name__}")

                # Bundle the problem for NATIVE evaluation
                framework_evaluator: Any
                if eval_mode == "native":
                    framework_evaluator = (problem, problem_state)
                else:
                    framework_evaluator = evaluator

                # Evosax adapter accesses this attribute during _adapter_init
                self._framework_evaluator = framework_evaluator

                step_logging = kwargs.pop("step_logging", None)

                self.engine = UniversalAdapterEngine(
                    framework_obj=strategy,
                    framework_params=params,
                    init_fn=init_fn,
                    step_fn=step_fn,
                    eval_mode=eval_mode,
                    eval_translator=eval_translator,
                    metrics_catalog=metrics_catalog,
                    pop_size=pop_size,
                    num_generations=num_generations,
                    maximize=maximize,
                    initial_population=initial_population,
                    evaluator=framework_evaluator,
                    malthusjax_evaluator=evaluator,
                    history_metrics=history_metrics,
                    state_has_randkey=False,
                    use_python_loop=use_python_loop,
                    backend_maximizes=backend_maximizes,
                    step_logging=step_logging,
                )

                for attribute, method in (
                    ("population_extractor", "_extract_initial_population"),
                    ("solution_extractor", "_extract_solution"),
                    ("archive_extractor", "_extract_archive"),
                ):
                    extractor = getattr(self, method, None)
                    if extractor is not None:
                        setattr(self.engine, attribute, extractor)

            def run_once(self, key: Any, unroll_factor: int = 1, compile: bool = True) -> Any:
                return self.engine.run_once(key, unroll_factor, compile)

            @property
            def default_output_options(self):
                return self.engine.default_output_options

            def run_with_options(self, key, options):
                return self.engine.run_with_options(key, options)

            def prepare(self, key: Any, **kwargs: Any) -> Any:
                return self.engine.prepare(key, **kwargs)

            def get_supported_metrics(self) -> list[Any]:
                """Returns the catalog of all metrics supported by this engine."""
                return self.engine.get_supported_metrics()

        AdaptedEngine.__name__ = f"{cls.__name__}Adapted"
        return AdaptedEngine

    return decorator
