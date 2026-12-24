"""Evaluation runner for computing metrics on inference results."""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
)
from concurrent.futures import (
    wait as futures_wait,
)
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
from extract_bench.evaluation.metrics.extract import datalab
from extract_bench.evaluation.metrics.extract.confidence_scoped.summary import pooled_leaderboard_confidence
from extract_bench.evaluation.metrics.extract.field_exclusions import project_evaluation_fields
from extract_bench.evaluation.scoring_windows import (
    CONFIDENCE_SIGNAL_COVERAGE,
    ScoringWindowValues,
    metric_base_name,
    windowed_metrics,
)
from extract_bench.evaluation.stats import (
    apply_cost_sidecar,
    build_cost_stats,
    build_failure_stats,
    build_operational_stats,
)
from extract_bench.inference.cost_contract import (
    COST_COMPLETE,
    COST_PER_PAGE_USD,
    COST_USD,
)
from extract_bench.schemas.evaluation import EvaluationResult, EvaluationSummary, MetricValue
from extract_bench.schemas.pipeline_io import InferenceResult
from extract_bench.schemas.product import ProductType
from extract_bench.test_cases import load_test_cases
from extract_bench.test_cases.rule_filters import filter_verified_test_rules
from extract_bench.test_cases.schema import (
    ExtractTestCase,
    TestCase,
)


def _is_infra_failure(result: EvaluationResult) -> bool:
    """Exclude harness errors from provider score padding."""
    if not result.error:
        return False
    return result.error.startswith(("Worker error:", "Evaluation error:", "Task execution error:"))


# When every document fails there are no observed scores to zero-fill.
# Only value metrics apply unconditionally. Grounding requires evidence.
_FALLBACK_METRIC_NAMES = tuple(
    metric.metric_name
    for metric in windowed_metrics(
        metrics=[
            MetricValue(metric_name=name, value=0.0)
            for name in (
                "extract_unified_value_precision",
                "extract_unified_value_recall",
                "extract_unified_value_f1",
            )
        ],
        latency_ms=0,
    )
)

# Metric prefixes NEVER zero-synthesized for a failed inference. The penalty
# convention exists so error-prone pipelines cannot game *accuracy* by dropping
# hard documents — extraction reliability is already captured by the value-F1
# zeros and the success counters. Confidence metrics instead measure how well
# the confidence model *ranks* an extraction's fields, which is undefined when
# no extraction happened; scoring them 0 conflates extraction reliability with
# confidence-model quality and makes one crashed document swing a small slice's
# mean by double digits. Failed documents drop out of confidence aggregates.
_FAILURE_SYNTHESIS_EXCLUDED_METRIC_PREFIXES: tuple[str, ...] = ("confidence_",)


def _eligible_for_failure_synthesis(metric_name: str) -> bool:
    return not metric_name.startswith(_FAILURE_SYNTHESIS_EXCLUDED_METRIC_PREFIXES)


# Longest a low-cost eval batch may go with NOTHING completing before the
# collector gives up on the workers still in flight. A hung worker cannot be
# cancelled once it is running, so this is the only cap that exists: without it
# a single document stuck in a network call holds the whole run open. The window
# restarts on every completion, so it only elapses when the pool has genuinely
# stopped making progress, and the gate below only enables it when the ground
# truth is small enough that eight silent minutes mean a hang, not real work.
_EVAL_WORKER_STALL_TIMEOUT_SECONDS = 8 * 60
# Ground truth is the stable input that determines evaluation complexity. Keep
# the stall guard only when every selected sidecar is at most this large.
_EVAL_STALL_TIMEOUT_MAX_GT_BYTES = 1 * 1024 * 1024
# Grace period for a SIGTERMed eval worker to die before we stop waiting on it.
_EVAL_WORKER_KILL_JOIN_SECONDS = 5
# ProcessPoolExecutor keeps its call queue pre-fed, so the tasks sitting in the
# pipe behind a hung worker are already flagged RUNNING and are indistinguishable
# from it in the parent -- a stall would zero-score up to a poolful of documents
# that never actually ran. Give a timed-out task one more shot on the fresh pool
# when there was queued work to blame; the genuinely hung one dies on the second
# strike, so this is bounded and the batch always shrinks.
_EVAL_WORKER_MAX_ATTEMPTS = 2


def _largest_selected_gt_file_bytes(
    test_cases: Iterable[TestCase],
    test_cases_dir: Path | None,
) -> int:
    """Largest GT sidecar among the test cases selected for this evaluation.

    Return 0 when any selected case cannot be mapped back to a GT file. The
    timeout gate treats 0 as unknown and stays disabled in that case.
    """
    if test_cases_dir is None:
        return 0

    sizes: list[int] = []
    for test_case in test_cases:
        source_path = Path(test_case.file_path)
        test_id_stem = Path(test_case.test_id).name
        candidates = [
            source_path.parent / f"{source_path.stem}.test.json",
            Path(test_cases_dir) / f"{test_id_stem}.test.json",
            Path(test_cases_dir) / f"{test_case.test_id}.test.json",
            source_path.parent / f"{source_path.parent.name}.test.json",
        ]
        gt_path = next((path for path in candidates if path.is_file()), None)
        if gt_path is None:
            return 0
        try:
            sizes.append(gt_path.stat().st_size)
        except OSError:
            return 0

    return max(sizes, default=0)


def _eval_stall_timeout_seconds(largest_gt_bytes: int) -> float | None:
    """Return the stall guard only when the ground truth is demonstrably small.

    An unconditional wall-clock limit cannot distinguish a hung network call
    from legitimate work on a citation-heavy long document. Ground-truth
    sidecars at or below the small-file limit retain the guard. Larger or
    unmeasurable ground truth waits for workers without a timeout.
    """
    if 0 < largest_gt_bytes <= _EVAL_STALL_TIMEOUT_MAX_GT_BYTES:
        return _EVAL_WORKER_STALL_TIMEOUT_SECONDS
    return None


def _drain_eval_futures(
    futures: Iterable[Future],
    timeout: float | None,
    on_done: Callable[[Future], None],
) -> tuple[set[Future], set[Future]]:
    """Hand every finished future to ``on_done``, bailing out on a stalled pool.

    Returns ``(timed_out, unstarted)``: the futures that were still *running*
    when ``timeout`` seconds passed with nothing completing, and the ones that
    had not started yet and were therefore cancelled cleanly. Both sets are
    empty on the normal path, where every future is drained. ``None`` disables
    the deadline and waits for every future.

    This is deliberately NOT ``for f in as_completed(futures): f.result(timeout=...)``
    -- that idiom looks like a per-worker cap but is a no-op, because
    ``as_completed`` only ever yields futures that are already done, so the
    ``result()`` timeout can never elapse. ``wait(..., FIRST_COMPLETED)`` puts
    the deadline where the blocking actually happens.

    The window is measured from the last completion rather than from each task's
    start, because a ProcessPool gives the parent no way to see when a queued
    task begins running. A slow document is only ever cut off once it is the
    thing holding the batch up, and a task merely queued behind a hung one is
    never mistaken for a hung task itself.
    """
    pending = set(futures)
    while pending:
        done, pending = futures_wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
        for future in done:
            on_done(future)
        if not done:
            # Nothing finished inside the window: the pool has stalled. Split
            # what is left into "running (unreclaimable, give up on it)" and
            # "never started (cancel and re-run on a fresh pool)". A future can
            # still finish in the gap between the wait timing out and this
            # sweep, so check for that first rather than failing a completed
            # evaluation.
            timed_out: set[Future] = set()
            unstarted: set[Future] = set()
            for future in pending:
                if future.done():
                    on_done(future)
                elif future.cancel():
                    unstarted.add(future)
                else:
                    timed_out.add(future)
            return timed_out, unstarted
    return set(), set()


def _shutdown_eval_pool(executor: ProcessPoolExecutor, *, force: bool) -> None:
    """Tear the eval pool down, killing stuck workers when ``force`` is set.

    On the normal path this is just a blocking ``shutdown``. On the stall path a
    blocking shutdown would re-create the very hang the timeout exists to escape
    (``shutdown(wait=True)`` waits on the hung worker), and there is no public
    API for evicting a running task -- so SIGTERM the worker processes and only
    then wait. That breaks the executor, which is fine: the caller has already
    cancelled everything still queued and re-submits it to a fresh pool.
    """
    if not force:
        executor.shutdown(wait=True)
        return
    # Snapshot before shutdown; the executor drops its process map on teardown.
    # Private attribute by necessity -- ProcessPoolExecutor exposes no way to
    # reach its workers -- so tolerate it being absent or reshaped.
    processes = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        try:
            if proc.is_alive():
                proc.terminate()
        except (OSError, ValueError):  # already reaped
            pass
    for proc in processes:
        try:
            proc.join(timeout=_EVAL_WORKER_KILL_JOIN_SECONDS)
        except (OSError, ValueError, AssertionError):
            pass


# Module-level worker function for ProcessPoolExecutor (must be picklable)
def _evaluate_single_worker(
    inference_result_dict: dict[str, Any],
    test_case_dict: dict[str, Any],
    verified_only: bool = False,
    collect_grounding: bool = False,
    omniextractbench: bool = False,
    auxiliary_metrics: bool = False,
) -> dict[str, Any]:
    """Score one serialized Extract result in a worker process."""
    try:
        inference_result = InferenceResult.model_validate(inference_result_dict)
        test_case = ExtractTestCase.model_validate(test_case_dict)
        if verified_only:
            test_case = filter_verified_test_rules(test_case)

        evaluator = ExtractEvaluator(
            collect_grounding=collect_grounding,
            omniextractbench=omniextractbench,
            auxiliary_metrics=auxiliary_metrics,
        )
        return evaluator.evaluate(inference_result, test_case).model_dump()
    except datalab.DatalabScoringError:
        raise
    except Exception as e:  # noqa: BLE001 - return a failed document to the parent process
        return {
            "test_id": test_case_dict.get("test_id", "unknown"),
            "example_id": inference_result_dict.get("request", {}).get("example_id", "unknown"),
            "pipeline_name": inference_result_dict.get("pipeline_name", "unknown"),
            "product_type": inference_result_dict.get("product_type", "unknown"),
            "success": False,
            "error": f"Worker error: {str(e)}",
            "metrics": [],
            "stats": [],
        }


class EvaluationRunner:
    """
    Runs evaluation on saved inference results.

    Loads inference results from output directory, matches them with test cases,
    and computes metrics using ExtractEvaluator.
    """

    def __init__(
        self,
        output_dir: Path,
        test_cases_dir: Path | None = None,
        verified_only: bool = False,
        collect_grounding: bool = False,
        omniextractbench: bool = False,
        auxiliary_metrics: bool = False,
    ) -> None:
        """
        Initialize the evaluation runner.

        :param output_dir: Directory containing inference results
        :param test_cases_dir: Optional directory containing test cases (if different from data)
        :param verified_only: Discard test rules explicitly marked verified=false
        :param collect_grounding: Save unified per-field verdicts for the detailed HTML report.
        :param omniextractbench: Include Datalab field-matching diagnostics.
        :param auxiliary_metrics: Include auxiliary extraction metrics.
        """
        self.output_dir = Path(output_dir)
        self.test_cases_dir = Path(test_cases_dir) if test_cases_dir else None
        self.verified_only = verified_only
        self.collect_grounding = collect_grounding
        self.omniextractbench = omniextractbench
        self.auxiliary_metrics = auxiliary_metrics

    def _load_inference_result(self, result_path: Path) -> InferenceResult | None:
        """
        Load an inference result from a JSON file.

        :param result_path: Path to the result JSON file
        :return: InferenceResult or None if loading fails
        """
        try:
            with result_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("product_type") != ProductType.EXTRACT:
            raise ValueError(f"Expected an Extract result in {result_path}")
        raw_output = data.get("raw_output")
        if not isinstance(raw_output, dict):
            return None
        cost_path = result_path.with_name(result_path.name.removesuffix(".result.json") + ".cost.json")
        apply_cost_sidecar(raw_output, cost_path)
        try:
            return InferenceResult.model_validate(data)
        except ValidationError:
            return None

    def _find_result_files(self, output_dir: Path) -> list[Path]:
        """
        Find all result JSON files in the output directory.

        :param output_dir: Directory to search
        :return: List of paths to result JSON files
        """
        result_files = []
        # Look for .result.json files (normalized results)
        for result_file in output_dir.rglob("*.result.json"):
            # Per-document artifact bundles (inline-image crops a parser saved
            # beside the document as ``<document>.images/``) can carry their own
            # ``*.result.json``; they are dependencies of the parent result, not
            # documents to score.
            relative_parts = result_file.relative_to(output_dir).parts[:-1]
            if any(part.endswith(".images") for part in relative_parts):
                continue
            result_files.append(result_file)
        return sorted(result_files)

    def _match_result_with_test_case(
        self,
        inference_result: InferenceResult,
        test_cases: dict[str, TestCase],
    ) -> TestCase | None:
        """
        Match an inference result with a test case by example_id/test_id.

        :param inference_result: The inference result
        :param test_cases: Dictionary mapping test_id to TestCase
        :return: Matching TestCase or None
        """
        example_id = inference_result.request.example_id
        # Try direct match first
        if example_id in test_cases:
            return test_cases[example_id]
        # Fall back to NFC-normalized comparison so that filenames whose
        # accented characters were stored as NFD on one side and NFC on
        # the other (common after a macOS round-trip) still match.
        example_id_nfc = unicodedata.normalize("NFC", example_id)
        example_id_nfc_stem = example_id_nfc.rsplit(".", 1)[0]
        for test_id, test_case in test_cases.items():
            test_id_nfc = unicodedata.normalize("NFC", test_id)
            if test_id_nfc == example_id_nfc or test_id_nfc == example_id_nfc_stem:
                return test_case
        return None

    def run_evaluation(
        self,
        product_type: str | None = None,
        pipeline_name: str | None = None,
        group: str | None = None,
        verbose: bool = False,
        use_rich: bool | None = None,
        max_workers: int | None = None,
    ) -> EvaluationSummary:
        """
        Run evaluation on all inference results in the output directory.

        :param product_type: Optional filter by product type
        :param pipeline_name: Optional filter by pipeline name
        :param group: Optional filter by group name
        :param verbose: Show detailed information about skipped results
        :param use_rich: Whether to use Rich for progress indication (default: auto-detect)
        :param max_workers: Number of worker threads for parallel evaluation (default: CPU count)
        :return: Evaluation summary with aggregated metrics
        """
        if product_type not in (None, ProductType.EXTRACT):
            raise ValueError(f"Unsupported product type: {product_type}")
        # Auto-detect Rich usage if not specified
        if use_rich is None:
            use_rich = sys.stdout.isatty() and not verbose
        console = Console() if use_rich else None
        # Load test cases if test_cases_dir is provided
        test_cases_dict: dict[str, TestCase] = {}
        if self.test_cases_dir is not None:
            test_cases = load_test_cases(
                root_dir=self.test_cases_dir,
                product_type=ProductType.EXTRACT.value,
            )
            # Filter by group if specified
            if group:
                original_count = len(test_cases)
                test_cases = [tc for tc in test_cases if tc.group == group]
                if verbose:
                    print(
                        f"📋 Filtered to {len(test_cases)} test cases in group '{group}' (from {original_count} total)"
                    )
            if self.verified_only:
                test_cases = [filter_verified_test_rules(tc) for tc in test_cases]
            for case in test_cases:
                if case.expected_output is None:
                    raise ValueError(f"Extract evaluation requires expected_output for {case.test_id}")
            test_cases_dict = {tc.test_id: tc for tc in test_cases}
            if verbose:
                print(f"📋 Loaded {len(test_cases_dict)} test cases")
                if test_cases_dict:
                    sample_ids = list(test_cases_dict.keys())[:3]
                    print(f"   Sample test_ids: {sample_ids}")

        # Find all result files
        result_files = self._find_result_files(self.output_dir)
        if verbose:
            print(f"📁 Found {len(result_files)} result files")

        # Filter by group if specified
        # Result files are saved as: output_dir/group/test_id.result.json
        # So we can filter by checking the parent directory name
        if group:
            original_file_count = len(result_files)
            result_files = [f for f in result_files if f.parent.name == group]
            if verbose:
                print(f"   Filtered to {len(result_files)} files in group '{group}' (from {original_file_count} total)")

        # Filter by pipeline if specified
        if pipeline_name:
            # Match a whole path component, not a substring: pipeline names in
            # the registry are prefixes of one another (`llamaextract_agentic`
            # vs `llamaextract_agentic_plus`, `extend_extract` vs
            # `extend_extract_max`), and a substring test silently pulls the
            # longer pipeline's results into the shorter one's scores.
            result_files = [f for f in result_files if pipeline_name in f.parent.parts]
            if verbose:
                print(f"   Filtered to {len(result_files)} files for pipeline '{pipeline_name}'")

        # Load and evaluate each result
        evaluation_results: list[EvaluationResult] = []
        successful = 0
        failed = 0
        skipped = 0
        # (pipeline, test_id) -> (error, failure metadata) for worker crashes and
        # timeouts. Turned into one zero-scored row each once healthy results have
        # established the metric set, so a document the evaluator could not score
        # still counts against the pipeline instead of vanishing.
        evaluation_failures: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}

        evaluations: list[tuple[InferenceResult, ExtractTestCase]] = []
        evaluator = ExtractEvaluator()
        for result_file in result_files:
            inference_result = self._load_inference_result(result_file)
            if inference_result is None:
                skipped += 1
                if verbose:
                    print(f"⚠️  Skipped {result_file.name}: Failed to load inference result")
                continue

            test_case = self._match_result_with_test_case(inference_result, test_cases_dict)
            if test_case is None:
                skipped += 1
                if verbose:
                    print(
                        f"⚠️  Skipped {result_file.name}: No matching test case found "
                        f"(example_id: {inference_result.request.example_id})"
                    )
                continue

            if not evaluator.can_evaluate(inference_result, test_case):
                skipped += 1
                continue
            evaluations.append((inference_result, test_case))

        total_to_evaluate = len(evaluations)

        # Plain-text progress logging for CI/non-TTY environments.
        # The log_progress closure is called unconditionally at each evaluation
        # site; it no-ops when Rich progress bars are active.
        eval_done = 0

        if not use_rich:
            print("=== Evaluation Plan ===")
            print(f"  Result files found: {len(result_files)} | Skipped: {skipped}")
            print(f"  Documents to evaluate: {total_to_evaluate}")
            print("=======================")

        def log_progress(test_id: str, status: str = "") -> None:
            """Log evaluation progress as plain text (no-op when Rich is active)."""
            nonlocal eval_done
            eval_done += 1
            if use_rich:
                return
            status_suffix = f": {status}" if status else ""
            print(
                f"  [{eval_done}/{total_to_evaluate}] {test_id}{status_suffix}",
                flush=True,
            )

        # Create progress bars if using Rich
        progress: Progress | None = None
        total_task_id: int | None = None

        if use_rich and console:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(
                    bar_width=None,
                    style="bright_blue",
                    complete_style="green",
                    finished_style="green",
                ),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TextColumn("•"),
                TextColumn("[cyan]{task.completed}/{task.total}"),
                TextColumn("•"),
                TimeElapsedColumn(),
                TextColumn("•"),
                TimeRemainingColumn(),
                console=console,
                expand=True,
            )
            total_task_id = progress.add_task(
                "[bold green]Total Evaluation[/bold green]",
                total=len(result_files),
            )
            progress.start()

        try:
            # Default to CPU count, but cap at 8 for CI environments
            num_workers = max_workers or min(os.cpu_count() or 4, 8)

            if total_to_evaluate > 0:
                worker_tasks = [
                    (
                        inf.model_dump(),
                        case.model_dump(),
                        self.verified_only,
                        self.collect_grounding,
                        self.omniextractbench,
                        self.auxiliary_metrics,
                    )
                    for inf, case in evaluations
                ]
                task_pipelines = [pipeline_name or inf.pipeline_name for inf, _ in evaluations]
                task_labels = [case.test_id for _, case in evaluations]

                largest_gt_bytes = _largest_selected_gt_file_bytes(test_cases_dict.values(), self.test_cases_dir)
                worker_timeout = _eval_stall_timeout_seconds(largest_gt_bytes)
                if verbose:
                    timeout_status = f"{worker_timeout:g}s" if worker_timeout is not None else "disabled"
                    print(
                        "ℹ️  Evaluation stall timeout "
                        f"{timeout_status}: largest_gt={largest_gt_bytes / 1024**2:.1f} MiB, "
                        f"limit={_EVAL_STALL_TIMEOUT_MAX_GT_BYTES / 1024**2:.1f} MiB"
                    )

                def _record_eval_result(result_dict: dict[str, Any]) -> None:
                    nonlocal successful, failed
                    eval_result = EvaluationResult.model_validate(result_dict)
                    evaluation_results.append(eval_result)

                    if eval_result.success:
                        successful += 1
                        log_progress(eval_result.test_id, "OK")
                    else:
                        failed += 1
                        log_progress(eval_result.test_id, "FAILED")

                # Collect results as they complete
                completed = 0

                def _note_completed() -> None:
                    """Advance the shared progress bar by one finished document."""
                    nonlocal completed
                    completed += 1
                    if progress and total_task_id is not None:
                        progress.update(total_task_id, completed=completed)  # type: ignore[arg-type]

                # (task, pipeline, progress label, attempts so far). Consumed a
                # batch at a time: a stalled pool is torn down and whatever it did
                # not finish is re-submitted to a fresh one, so a hung document
                # costs its own evaluation and nothing else's.
                type TaskEntry = tuple[tuple[Any, ...], str, str, int]
                pending_tasks: list[TaskEntry] = [
                    (task, task_pipeline, label, 0)
                    for task, task_pipeline, label in zip(worker_tasks, task_pipelines, task_labels, strict=True)
                ]
                # Refilled per batch (cleared + updated, never reassigned, so the
                # handler below closes over a stable mapping).
                future_tasks: dict[Future, TaskEntry] = {}

                def _handle_future(future: Future) -> None:
                    try:
                        result = future.result()
                    except datalab.DatalabScoringError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - workers can raise arbitrary exceptions
                        # Worker process error: recorded here, scored as a zero
                        # row once the metric set is known.
                        _task, task_pipeline, test_id, _attempts = future_tasks[future]
                        evaluation_failures[(task_pipeline, test_id)] = (
                            f"Evaluation worker error: {type(exc).__name__}: {exc}",
                            {"evaluation_worker_error": True, "error_type": type(exc).__name__},
                        )
                        log_progress(test_id, "FAILED (worker error)")
                    else:
                        _record_eval_result(result)

                    # Update progress (can't do this in worker due to separate processes)
                    _note_completed()

                def _fail_timed_out(entry: TaskEntry) -> None:
                    assert worker_timeout is not None
                    _task, task_pipeline, test_id, _attempts = entry
                    evaluation_failures[(task_pipeline, test_id)] = (
                        f"Evaluation timed out after {worker_timeout:g}s",
                        {"evaluation_timeout": True, "timeout_seconds": worker_timeout},
                    )
                    log_progress(test_id, f"FAILED (worker timed out after {worker_timeout}s)")
                    _note_completed()

                while pending_tasks:
                    # Use ProcessPoolExecutor for true parallelism (bypasses GIL)
                    executor = ProcessPoolExecutor(max_workers=num_workers)
                    stalled = False
                    try:
                        # Submit all tasks
                        futures = [
                            executor.submit(_evaluate_single_worker, *task)
                            for task, _pipeline, _label, _n in pending_tasks
                        ]
                        future_tasks.clear()
                        future_tasks.update(zip(futures, pending_tasks, strict=True))

                        timed_out, unstarted = _drain_eval_futures(futures, worker_timeout, _handle_future)
                        stalled = bool(timed_out or unstarted)

                        # Keep submission order so a retried batch behaves like the
                        # original one.
                        retry: list[TaskEntry] = []
                        for future, entry in future_tasks.items():
                            if future in unstarted:
                                retry.append(entry)
                            elif future in timed_out:
                                entry_task, entry_pipeline, label, attempts = entry
                                # Only worth a re-run if something was queued behind
                                # this batch: that is the case where the pool's
                                # pre-fed call queue makes a never-started task look
                                # like a running one. With nothing queued, a RUNNING
                                # future really was running, so blame it directly.
                                if unstarted and attempts + 1 < _EVAL_WORKER_MAX_ATTEMPTS:
                                    retry.append((entry_task, entry_pipeline, label, attempts + 1))
                                else:
                                    _fail_timed_out(entry)
                        if not timed_out and len(retry) == len(future_tasks):
                            # The batch stalled without a single task completing or
                            # even starting -- a pool that never came up. Retrying
                            # the identical batch would spin forever, so fail it.
                            for entry in retry:
                                _fail_timed_out(entry)
                            retry = []
                        pending_tasks = retry
                    finally:
                        _shutdown_eval_pool(executor, force=stalled)

        finally:
            # Stop progress display
            if progress:
                progress.stop()

        # Stamp tags from test cases onto evaluation results
        for result in evaluation_results:
            tc = test_cases_dict.get(result.test_id)  # type: ignore[assignment]
            if tc is not None:
                result.tags = list(tc.tags)

        # Penalize evaluation and inference failures with the same synthesis
        # path. Evaluation failures go first so a stale inference error for the
        # same pipeline/test pair cannot create a second row or failed count.
        # Without this, errored cases would be silently dropped from the
        # aggregation denominator, masking pipeline reliability problems.
        if test_cases_dict:
            evaluation_failure_entries = [
                {
                    "example_id": test_id,
                    "_pipeline_dir": failure_pipeline,
                    "error": error,
                    "_failure_metadata": metadata,
                }
                for (failure_pipeline, test_id), (error, metadata) in evaluation_failures.items()
            ]
            evaluated_result_keys = {(pipeline_name or r.pipeline_name, r.test_id) for r in evaluation_results}
            synthesized_evaluation_failures = self._synthesize_failure_results(
                failure_entries=evaluation_failure_entries,
                evaluated_result_keys=evaluated_result_keys,
                test_cases_dict=test_cases_dict,
                successful_results=evaluation_results,
                pipeline_name=pipeline_name,
            )
            if synthesized_evaluation_failures:
                evaluation_results.extend(synthesized_evaluation_failures)
                failed += len(synthesized_evaluation_failures)
                if verbose:
                    print(
                        f"  Penalized {len(synthesized_evaluation_failures)} evaluation failures "
                        "with zero-scored results"
                    )

            # If no row could be synthesized for a failure, keep it in the
            # operational failure count without counting it twice.
            represented_evaluation_failures = {
                (result.pipeline_name, result.test_id) for result in synthesized_evaluation_failures
            }
            failed += len(set(evaluation_failures) - represented_evaluation_failures)

            inference_errors = self._load_inference_errors(self.output_dir, pipeline_name=pipeline_name)
            evaluated_result_keys = {(pipeline_name or r.pipeline_name, r.test_id) for r in evaluation_results}
            synthesized_inference_failures = self._synthesize_failure_results(
                failure_entries=inference_errors,
                evaluated_result_keys=evaluated_result_keys,
                test_cases_dict=test_cases_dict,
                successful_results=evaluation_results,
                pipeline_name=pipeline_name,
            )
            if synthesized_inference_failures:
                evaluation_results.extend(synthesized_inference_failures)
                failed += len(synthesized_inference_failures)
                if verbose:
                    print(
                        f"  Penalized {len(synthesized_inference_failures)} inference failures with zero-scored results"
                    )

            # Penalize missing predictions: pipelines that never emitted a
            # ``*.result.json`` for a given test case AND have no entry in
            # ``_errors.json`` are otherwise silently dropped from the
            # denominator. Inject zero
            # scores for every such (pipeline × test_case) pair.
            missing = self._synthesize_missing_attempts(
                output_dir=self.output_dir,
                evaluation_results=evaluation_results,
                test_cases_dict=test_cases_dict,
                pipeline_name=pipeline_name,
            )
            if missing:
                evaluation_results.extend(missing)
                failed += len(missing)
                if verbose:
                    print(
                        f"  Penalized {len(missing)} missing predictions "
                        f"(pipeline produced no result.json) with zero-scored results"
                    )

        # Provider time and spend survive scoring failures and worker crashes.
        inference_stats = {(inf.pipeline_name, tc.test_id): build_operational_stats(inf) for inf, tc in evaluations}
        for result in evaluation_results:
            operational_stats = inference_stats.get((result.pipeline_name, result.test_id))
            if operational_stats is not None:
                names = {stat.name for stat in operational_stats}
                result.stats = [stat for stat in result.stats if stat.name not in names] + operational_stats

        # Aggregate metrics
        aggregate_metrics = self._aggregate_metrics(evaluation_results)
        aggregate_diagnostic_metrics = self._aggregate_metrics(
            evaluation_results,
            metric_list_name="diagnostic_metrics",
        )

        # Aggregate operational stats
        aggregate_stats = self._aggregate_stats(evaluation_results)

        # Aggregate per-tag metrics
        tag_metrics = self._aggregate_tag_metrics(evaluation_results)

        return EvaluationSummary(
            total_examples=len(evaluation_results),
            successful=successful,
            failed=failed,
            skipped=skipped,
            aggregate_metrics=aggregate_metrics,
            aggregate_diagnostic_metrics=aggregate_diagnostic_metrics,
            per_example_results=evaluation_results,
            tag_metrics=tag_metrics,
            completed_at=None,  # Will be set by caller
            aggregate_stats=aggregate_stats,
        )

    def _find_pipeline_dirs(
        self,
        output_dir: Path,
        pipeline_name: str | None = None,
    ) -> list[Path]:
        """Discover pipeline roots at or immediately below ``output_dir``.

        A direct pipeline output root matches the requested name or contains
        ``_metadata.json`` in an unfiltered run. Its children are document groups. When
        ``output_dir`` is a multi-pipeline parent, a child is considered a
        pipeline directory when it contains either ``_metadata.json`` or at
        least one ``*.result.json`` file. The result is sorted by name and
        optionally filtered to a single pipeline.
        """
        if not output_dir.is_dir():
            return []
        if output_dir.name == pipeline_name or (pipeline_name is None and (output_dir / "_metadata.json").exists()):
            return [output_dir]
        candidates: list[Path] = []
        for child in sorted(output_dir.iterdir()):
            if not child.is_dir():
                continue
            if pipeline_name is not None and child.name != pipeline_name:
                continue
            if (child / "_metadata.json").exists():
                candidates.append(child)
                continue
            try:
                next(child.rglob("*.result.json"))
            except StopIteration:
                continue
            candidates.append(child)
        return candidates

    def _load_inference_errors(
        self,
        output_dir: Path,
        *,
        pipeline_name: str | None,
    ) -> list[dict[str, Any]]:
        """Load inference-time error entries from ``_errors.json`` files.

        Pipeline runners write a per-pipeline ``_errors.json`` at the pipeline's
        output root with one entry per test case that failed inference (no
        ``.result.json`` was produced). This method aggregates entries across
        every ``_errors.json`` under ``output_dir`` and tags each with the
        pipeline directory the file came from so downstream filtering by
        pipeline still works.
        """
        errors: list[dict[str, Any]] = []
        for errors_path in output_dir.rglob("_errors.json"):
            # `_errors.json` is always written at the pipeline's output root, so
            # the owning pipeline is the parent directory name. Compare it
            # exactly rather than as a substring: registry names are prefixes of
            # one another (`llamaextract_agentic` vs `llamaextract_agentic_plus`),
            # and a substring test would charge one pipeline's inference
            # failures against another's score.
            if pipeline_name is not None and errors_path.parent.name != pipeline_name:
                continue
            try:
                raw = json.loads(errors_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, list):
                continue
            pipeline_dir_name = errors_path.parent.name
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                # Tag with the pipeline directory name so synthesis can recover
                # pipeline_name when the runner-level filter is unset.
                tagged = dict(entry)
                cost_path = errors_path.parent / f"{entry.get('example_id')}.cost.json"
                apply_cost_sidecar(tagged, cost_path)
                tagged.setdefault("_pipeline_dir", pipeline_dir_name)
                errors.append(tagged)
        return errors

    def _failure_diagnostics(
        self,
        names: set[str],
        case: TestCase,
        metadata: dict[str, Any],
    ) -> list[MetricValue]:
        # Datalab eligibility depends on this document's schema and reference,
        # even when no other prediction succeeded to supply a metric template.
        diagnostics = [
            MetricValue(metric_name=name, value=0.0, metadata=metadata)
            for name in sorted(names)
            if not name.startswith(datalab.PREFIX)
        ]
        if self.omniextractbench:
            expected, _, schema, _ = project_evaluation_fields(
                case.expected_output,
                None,
                case.data_schema,
                case.get_extract_field_rules(),
            )
            missing = datalab.field_matching_metrics(None, expected, schema, test_id=case.test_id)
            for metric in missing:
                metric.metadata.update(metadata)
            diagnostics.extend(windowed_metrics(missing, latency_ms=0))
        return diagnostics

    def _synthesize_failure_results(
        self,
        *,
        failure_entries: list[dict[str, Any]],
        evaluated_result_keys: set[tuple[str, str]],
        test_cases_dict: dict[str, TestCase],
        successful_results: list[EvaluationResult],
        pipeline_name: str | None,
    ) -> list[EvaluationResult]:
        """Synthesize one zero-scored result per failed pipeline/test pair.

        For every test case named in ``failure_entries`` that has no evaluation
        result for the same pipeline, emit exactly one ``EvaluationResult`` with
        ``success=True`` and every metric set to ``0.0`` so the aggregator
        includes the failure in macro averages. This handles both inference and
        evaluation failures and deduplicates repeated attempts by
        ``(pipeline_name, test_id)``: a retried inference logs one ``_errors.json``
        entry per attempt, and each extra entry used to become an extra zero
        row, turning "N documents failed" into a drop several times larger than
        N warrants. Without any synthesis, pipelines that error out silently on a
        subset of cases get the same score as if those cases had never existed.

        The metric-name set is the set of metric names that appeared on that
        pipeline's successful results, falling back to the product's headline
        metrics when the pipeline failed on every document. Diagnostic metrics
        get the same treatment so any per-pipeline diagnostic averages also get
        penalized.
        """
        if not failure_entries:
            return []

        per_pipeline_metrics: dict[str, set[str]] = {}
        per_pipeline_diagnostic_metrics: dict[str, set[str]] = {}
        for r in successful_results:
            if not r.success:
                continue
            pipe = pipeline_name or r.pipeline_name
            for m in r.metrics:
                if _eligible_for_failure_synthesis(m.metric_name):
                    per_pipeline_metrics.setdefault(pipe, set()).add(m.metric_name)
            for m in r.diagnostic_metrics:
                if _eligible_for_failure_synthesis(m.metric_name):
                    per_pipeline_diagnostic_metrics.setdefault(pipe, set()).add(m.metric_name)

        synthesized: list[EvaluationResult] = []
        penalized_result_keys: set[tuple[str, str]] = set()
        for entry in failure_entries:
            example_id = entry.get("example_id")
            if not isinstance(example_id, str) or not example_id:
                continue
            test_case = self._match_example_id_to_test_case(example_id, test_cases_dict)
            if test_case is None:
                continue
            failure_pipeline = str(pipeline_name or entry.get("_pipeline_dir") or "")
            result_key = (failure_pipeline, test_case.test_id)
            if result_key in evaluated_result_keys or result_key in penalized_result_keys:
                continue
            penalized_result_keys.add(result_key)

            metric_names = set(per_pipeline_metrics.get(failure_pipeline, set()))
            diagnostic_metric_names = set(per_pipeline_diagnostic_metrics.get(failure_pipeline, set()))
            if not metric_names and not diagnostic_metric_names:
                metric_names = set(_FALLBACK_METRIC_NAMES)

            error_msg = str(entry.get("error", "inference_failed"))
            provided_metadata = entry.get("_failure_metadata")
            if isinstance(provided_metadata, dict):
                failure_metadata = dict(provided_metadata)
                rendered_error = error_msg
            else:
                failure_metadata = {"inference_failed": True, "error_type": entry.get("error_type")}
                rendered_error = f"Inference failed: {error_msg}"
            failure_stats = build_failure_stats(entry)
            synthesized.append(
                EvaluationResult(
                    test_id=test_case.test_id,
                    example_id=example_id,
                    pipeline_name=failure_pipeline,
                    product_type=ProductType.EXTRACT.value,
                    success=True,
                    metrics=[
                        MetricValue(metric_name=name, value=0.0, metadata=failure_metadata)
                        for name in sorted(metric_names)
                    ],
                    diagnostic_metrics=self._failure_diagnostics(
                        diagnostic_metric_names,
                        test_case,
                        failure_metadata,
                    ),
                    stats=failure_stats,
                    error=rendered_error,
                    job_id=entry.get("job_id"),
                    tags=list(test_case.tags),
                )
            )
        return synthesized

    def _synthesize_missing_attempts(
        self,
        *,
        output_dir: Path,
        evaluation_results: list[EvaluationResult],
        test_cases_dict: dict[str, TestCase],
        pipeline_name: str | None,
    ) -> list[EvaluationResult]:
        """Synthesize zero-scored results for (pipeline × test_case) pairs that
        produced no prediction at all (no ``*.result.json`` and no entry in any
        ``_errors.json``). Missing predictions
        are penalized as zeros so pipelines that silently skip a subset of
        documents don't appear better than pipelines that emit (wrong) outputs.

        Without an explicit pipeline name, only zero-fill pipelines with a
        successful result.
        """
        if not test_cases_dict:
            return []
        pipeline_dirs = self._find_pipeline_dirs(output_dir, pipeline_name)
        if not pipeline_dirs:
            return []

        # A named run is scoped to one directory, even if cached predictions
        # still carry the pipeline name from before the directory was renamed.
        accounted = {(pipeline_name or r.pipeline_name, r.test_id) for r in evaluation_results}

        per_pipeline_metrics: dict[str, set[str]] = {}
        per_pipeline_diag_metrics: dict[str, set[str]] = {}
        for r in evaluation_results:
            if not r.success:
                continue
            pipe = pipeline_name or r.pipeline_name
            per_pipeline_metrics.setdefault(pipe, set()).update(m.metric_name for m in r.metrics)
            per_pipeline_diag_metrics.setdefault(pipe, set()).update(m.metric_name for m in r.diagnostic_metrics)

        synthesized: list[EvaluationResult] = []
        failure_metadata = {"missing_prediction": True}
        for pipeline_dir in pipeline_dirs:
            pipe = pipeline_dir.name
            metric_names = per_pipeline_metrics.get(pipe, set())
            diag_names = per_pipeline_diag_metrics.get(pipe, set())
            if not metric_names and not diag_names:
                # Only a named pipeline is known to have attempted the whole dataset.
                if pipeline_name is None:
                    continue
                metric_names = set(_FALLBACK_METRIC_NAMES)
            for tc in test_cases_dict.values():
                if (pipe, tc.test_id) in accounted:
                    continue
                cost_path = pipeline_dir / f"{tc.test_id}.cost.json"
                cost_raw: dict[str, Any] = {}
                apply_cost_sidecar(cost_raw, cost_path)
                synthesized.append(
                    EvaluationResult(
                        test_id=tc.test_id,
                        example_id=tc.test_id,
                        pipeline_name=pipe,
                        product_type=ProductType.EXTRACT.value,
                        success=True,
                        metrics=[
                            MetricValue(metric_name=name, value=0.0, metadata=dict(failure_metadata))
                            for name in sorted(metric_names)
                        ],
                        diagnostic_metrics=self._failure_diagnostics(
                            diag_names,
                            tc,
                            failure_metadata,
                        ),
                        stats=build_cost_stats(cost_raw),
                        error="No prediction emitted",
                        tags=list(tc.tags),
                    )
                )
        return synthesized

    def _match_example_id_to_test_case(
        self,
        example_id: str,
        test_cases_dict: dict[str, TestCase],
    ) -> TestCase | None:
        """Best-effort match of an ``_errors.json`` example_id to a test case.

        Mirrors the matching used for successful results: tries direct test_id
        match first, then NFC-normalized comparisons, then suffix match
        (``group/<example_id>``) for the common layout where example_id is the
        bare stem.
        """
        if example_id in test_cases_dict:
            return test_cases_dict[example_id]
        example_id_nfc = unicodedata.normalize("NFC", example_id)
        suffix = f"/{example_id_nfc}"
        for test_id, test_case in test_cases_dict.items():
            test_id_nfc = unicodedata.normalize("NFC", test_id)
            if test_id_nfc == example_id_nfc or test_id_nfc.endswith(suffix):
                return test_case
        return None

    def _aggregate_metrics(
        self,
        evaluation_results: list[EvaluationResult],
        *,
        metric_list_name: str = "metrics",
    ) -> dict[str, float]:
        """
        Aggregate metrics across all evaluation results.

        :param evaluation_results: List of individual evaluation results
        :param metric_list_name: EvaluationResult metric list attribute to aggregate
        :return: Dictionary of aggregated metric values
        """
        if not evaluation_results:
            return {}

        # Collect all metric values by metric name
        metric_values: dict[str, list[float]] = {}
        # Also collect counts from metadata (for rules, etc.)
        metric_counts: dict[str, list[tuple[int, int]]] = {}  # (passed, total) pairs
        metric_verified_counts: dict[str, list[tuple[int, int]]] = {}  # (verified_passed, verified_total) pairs
        metric_prf_counts: dict[str, list[tuple[int, int, int]]] = {}  # (tp, fp, fn) triples
        metric_score_sums: dict[str, list[tuple[float, float]]] = {}  # (score_sum, score_count)
        metric_count_sums: dict[str, list[int]] = {}  # count totals
        confidence_counts: list[tuple[MetricValue, float | None]] = []

        # Pad score averages for provider failures. Harness errors carry no provider score.
        failures = sum(1 for r in evaluation_results if not r.success and not _is_infra_failure(r))

        for result in evaluation_results:
            if not result.success:
                continue
            result_metrics = result.diagnostic_metrics if metric_list_name == "diagnostic_metrics" else result.metrics
            for metric in result_metrics:
                if metric.metric_name == f"{CONFIDENCE_SIGNAL_COVERAGE}@{ScoringWindowValues.EXTENDED}":
                    latency_ms = next((stat.value for stat in result.stats if stat.name == "latency_ms"), None)
                    confidence_counts.append((metric, latency_ms))
                if metric.metric_name not in metric_values:
                    metric_values[metric.metric_name] = []
                metric_values[metric.metric_name].append(metric.value)

                # Extract counts from metadata if available
                if metric.metadata and "passed" in metric.metadata and "total" in metric.metadata:
                    if metric.metric_name not in metric_counts:
                        metric_counts[metric.metric_name] = []
                    passed = metric.metadata.get("passed", 0)
                    total = metric.metadata.get("total", 0)
                    if isinstance(passed, int) and isinstance(total, int):
                        metric_counts[metric.metric_name].append((passed, total))

                if metric.metadata and "verified_passed" in metric.metadata and "verified_total" in metric.metadata:
                    if metric.metric_name not in metric_verified_counts:
                        metric_verified_counts[metric.metric_name] = []
                    verified_passed = metric.metadata.get("verified_passed", 0)
                    verified_total = metric.metadata.get("verified_total", 0)
                    if isinstance(verified_passed, int) and isinstance(verified_total, int):
                        metric_verified_counts[metric.metric_name].append((verified_passed, verified_total))

                if metric.metadata and "count" in metric.metadata:
                    count = metric.metadata.get("count")
                    if isinstance(count, int):
                        if metric.metric_name not in metric_count_sums:
                            metric_count_sums[metric.metric_name] = []
                        metric_count_sums[metric.metric_name].append(count)

                if metric.metadata and {"tp", "fp", "fn"}.issubset(metric.metadata):
                    tp = metric.metadata.get("tp")
                    fp = metric.metadata.get("fp")
                    fn = metric.metadata.get("fn")
                    if isinstance(tp, int) and isinstance(fp, int) and isinstance(fn, int):
                        if metric.metric_name not in metric_prf_counts:
                            metric_prf_counts[metric.metric_name] = []
                        metric_prf_counts[metric.metric_name].append((tp, fp, fn))

                if metric.metadata and "score_sum" in metric.metadata and "score_count" in metric.metadata:
                    score_sum = metric.metadata.get("score_sum")
                    score_count = metric.metadata.get("score_count")
                    if (
                        isinstance(score_sum, (int, float))
                        and not isinstance(score_sum, bool)
                        and isinstance(score_count, (int, float))
                        and not isinstance(score_count, bool)
                        and score_count > 0
                    ):
                        metric_score_sums.setdefault(metric.metric_name, []).append(
                            (float(score_sum), float(score_count))
                        )

        if failures > 0:
            for metric_name, values in metric_values.items():
                if metric_name in metric_count_sums:
                    continue
                if all(0.0 <= v <= 1.0 for v in values):
                    values.extend([0.0] * failures)

        # Compute averages
        aggregate: dict[str, float] = {}
        if len(confidence_counts) > 0 and len({r.pipeline_name for r in evaluation_results}) == 1:
            aggregate.update(pooled_leaderboard_confidence(confidence_counts))
        for metric_name, values in metric_values.items():
            if values:
                aggregate[f"avg_{metric_name}"] = sum(values) / len(values)
                aggregate[f"min_{metric_name}"] = min(values)
                aggregate[f"max_{metric_name}"] = max(values)

        # Aggregate counts for metrics that have them
        for metric_name, count_pairs in metric_counts.items():
            total_passed = sum(passed for passed, _ in count_pairs)
            total_rules = sum(total for _, total in count_pairs)
            if total_rules > 0:
                aggregate[f"total_{metric_name}_passed"] = float(total_passed)
                aggregate[f"total_{metric_name}_evaluated"] = float(total_rules)
                aggregate[f"micro_{metric_name}"] = total_passed / total_rules

        for metric_name, count_pairs in metric_verified_counts.items():
            total_passed = sum(passed for passed, _ in count_pairs)
            total_rules = sum(total for _, total in count_pairs)
            if total_rules > 0:
                aggregate[f"total_verified_{metric_name}_passed"] = float(total_passed)
                aggregate[f"total_verified_{metric_name}_evaluated"] = float(total_rules)
                aggregate[f"micro_verified_{metric_name}"] = total_passed / total_rules

        # Aggregate precision/recall/F1-style metrics from TP/FP/FN metadata.
        # Keep avg_* as the existing document-weighted macro average and expose
        # pooled counters through explicit micro_* metrics.
        for metric_name, count_triples in metric_prf_counts.items():
            tp = sum(item[0] for item in count_triples)
            fp = sum(item[1] for item in count_triples)
            fn = sum(item[2] for item in count_triples)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            base_name = metric_base_name(metric_name)
            if base_name.endswith("_precision"):
                aggregate[f"micro_{metric_name}"] = precision
            elif base_name.endswith("_recall"):
                aggregate[f"micro_{metric_name}"] = recall
            elif base_name.endswith("_f1"):
                aggregate[f"micro_{metric_name}"] = f1
            elif base_name.endswith("accuracy"):
                total = tp + fp + fn
                if total > 0:
                    aggregate[f"micro_{metric_name}"] = tp / total
            aggregate[f"total_{metric_name}_tp"] = float(tp)
            aggregate[f"total_{metric_name}_fp"] = float(fp)
            aggregate[f"total_{metric_name}_fn"] = float(fn)
            if base_name.endswith("pass_rate") and metric_name not in metric_counts:
                total = tp + fp + fn
                if total > 0:
                    aggregate[f"micro_{metric_name}"] = tp / total

        for metric_name, score_pairs in metric_score_sums.items():
            score_sum = sum(item[0] for item in score_pairs)
            score_count = sum(item[1] for item in score_pairs)
            if score_count > 0:
                aggregate[f"micro_{metric_name}"] = score_sum / score_count

        # Aggregate explicit count totals (e.g., unmatched elements)
        for metric_name, counts in metric_count_sums.items():
            aggregate[f"total_{metric_name}"] = float(sum(counts))

        return aggregate

    def _aggregate_tag_metrics(self, evaluation_results: list[EvaluationResult]) -> dict[str, dict[str, float]]:
        """
        Aggregate metrics grouped by tag.

        Groups results by tag, then calls _aggregate_metrics for each group.
        Adds example_count to each tag's metrics.

        :param evaluation_results: List of individual evaluation results
        :return: Dict keyed by tag name, each value containing aggregated metrics
        """
        from collections import defaultdict

        tag_groups: dict[str, list[EvaluationResult]] = defaultdict(list)
        for result in evaluation_results:
            for tag in result.tags:
                tag_groups[tag].append(result)

        tag_metrics: dict[str, dict[str, float]] = {}
        for tag, results in sorted(tag_groups.items()):
            metrics = self._aggregate_metrics(results)
            metrics["example_count"] = float(len(results))
            tag_metrics[tag] = metrics

        return tag_metrics

    def _aggregate_stats(self, evaluation_results: list[EvaluationResult]) -> dict[str, dict[str, Any]]:
        """
        Aggregate operational stats across all evaluation results.

        Collects recorded operational stats from every Extract attempt,
        independently of quality windows and success. Other products retain
        successful-result statistics. Computes totals, means, and percentiles.

        :param evaluation_results: List of individual evaluation results
        :return: Dict keyed by stat name, each value containing aggregates + unit
        """
        # Collect values and units by stat name
        stat_values: dict[str, list[float]] = {}
        stat_units: dict[str, str] = {}
        for r in evaluation_results:
            for s in r.stats:
                stat_values.setdefault(s.name, []).append(s.value)
                stat_units[s.name] = s.unit

        aggregate: dict[str, dict[str, Any]] = {}
        for name, values in stat_values.items():
            values_sorted = sorted(values)
            n = len(values_sorted)

            def percentile(p: int, n: int = n, values_sorted: list[float] = values_sorted) -> float:
                idx = int(n * p / 100)
                return values_sorted[min(idx, n - 1)]

            aggregate[name] = {
                "total": sum(values),
                "avg": sum(values) / n,
                "min": min(values),
                "max": max(values),
                "p50": percentile(50),
                "p90": percentile(90),
                "p95": percentile(95),
                "p99": percentile(99),
                "count": n,
                "unit": stat_units[name],
            }

        if any(value == 0 for value in stat_values.get(COST_COMPLETE, [])):
            aggregate.pop(COST_USD, None)
            aggregate.pop(COST_PER_PAGE_USD, None)
        return aggregate
