"""Command-line interface for running inference."""

import asyncio
import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import fire  # type: ignore[import-untyped, unused-ignore]
from rich.console import Console
from rich.table import Table

from extract_bench.inference.pipelines import get_pipeline, list_pipelines
from extract_bench.inference.providers.extract import PROVIDER_EXTRAS
from extract_bench.inference.providers.extract.cli_harness import AGENTS, HARNESS_VERSION, CodingAgentProvider
from extract_bench.inference.providers.registry import check_run_dependencies, create_provider
from extract_bench.inference.renormalize import renormalize_results
from extract_bench.inference.runner import DEFAULT_TIMEOUT_RETRIES, InferenceRunner
from extract_bench.schemas.product import ProductType
from extract_bench.test_cases import load_test_cases


class InferenceCLI:
    """Command-line interface for running inference on PDFs."""

    def list_pipelines(self) -> None:
        """List extraction pipelines, their providers and the extras that install them."""
        table = Table(title="Extract", header_style="bold magenta", box=None)
        table.add_column("Pipeline Name", style="cyan", overflow="fold")
        table.add_column("Provider", style="green", no_wrap=True)
        table.add_column("Install extra", no_wrap=True)
        for name in list_pipelines():
            spec = get_pipeline(name)
            if spec.product_type == ProductType.EXTRACT:
                table.add_row(name, spec.provider_name, PROVIDER_EXTRAS.get(spec.provider_name))
        Console().print(table)

    def run(
        self,
        pipeline: str,
        input_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        pipeline_name_override: str | None = None,
        max_concurrent: int = 20,
        save_raw: bool = True,
        save_normalized: bool = True,
        force: bool = False,
        verbose: bool = False,
        no_rich: bool = False,
        group: str | None = None,
        tags: str | tuple[str, ...] | list[str] | None = None,
        per_file_timeout: float | None = None,
        timeout_retries: int = DEFAULT_TIMEOUT_RETRIES,
        force_exit_on_completion: bool = True,
        shuffle_seed: int | None = None,
        max_concurrent_pages: int | None = None,
        harness_version: str | None = None,
    ) -> int:
        """
        Run extraction on documents with schema sidecars.

        Args:
            pipeline: Pipeline name (e.g., 'llamaextract_agentic', 'llamaextract_agentic_plus')
            input_dir: Directory containing files to process (default: ./data)
            output_dir: Directory to save inference results (default: './output')
            pipeline_name_override: Pipeline name override (default: uses pipeline name)
            max_concurrent: Maximum concurrent inference requests (default: 20)
            max_concurrent_pages: Source PDF page budget; oversized documents run alone.
            save_raw: Save raw inference results (default: True)
            save_normalized: Save normalized inference results (default: True)
            force: Force regeneration even if results already exist (default: False)
            verbose: Enable verbose output (default: False)
            no_rich: Disable Rich output for CI environments (default: False)
            group: Optional group name to filter test cases (e.g., 'arxiv_math')
            tags: Tags for this run - comma-separated string or list (e.g., 'nightly,production')
            per_file_timeout: Explicit run-level max seconds per file. Overrides any
                per-pipeline value. None (default) → use the pipeline's per_file_timeout,
                falling back to 10800s for Extract (maximum).
            timeout_retries: Number of retries on per-file timeout; Extract requires 0
            shuffle_seed: Reproducible shuffle of sorted test IDs; None preserves input order.
            force_exit_on_completion: Force process exit after inference completes to
                avoid waiting on zombie provider threads (default: True)

        Returns:
            Exit code (0 for success, non-zero for failure)
        """
        if input_dir is None:
            input_dir = "./data"
        return self._run_test_cases(
            test_cases_dir=Path(input_dir),
            output_dir=Path(output_dir) if output_dir is not None else Path("./output"),
            pipeline=pipeline,
            pipeline_name_override=pipeline_name_override,
            max_concurrent=max_concurrent,
            max_concurrent_pages=max_concurrent_pages,
            save_raw=save_raw,
            save_normalized=save_normalized,
            force=force,
            verbose=verbose,
            no_rich=no_rich,
            group=group,
            tags=tags,
            per_file_timeout=per_file_timeout,
            timeout_retries=timeout_retries,
            force_exit_on_completion=force_exit_on_completion,
            shuffle_seed=shuffle_seed,
            harness_version=harness_version,
        )

    def _run_test_cases(
        self,
        test_cases_dir: Path,
        output_dir: Path,
        pipeline: str,
        pipeline_name_override: str | None,
        max_concurrent: int,
        save_raw: bool,
        save_normalized: bool,
        force: bool,
        verbose: bool,
        no_rich: bool,
        group: str | None,
        tags: str | tuple[str, ...] | list[str] | None,
        per_file_timeout: float | None = None,
        timeout_retries: int = DEFAULT_TIMEOUT_RETRIES,
        force_exit_on_completion: bool = True,
        shuffle_seed: int | None = None,
        max_concurrent_pages: int | None = None,
        harness_version: str | None = None,
    ) -> int:
        """Internal method to run inference on test cases."""
        try:
            # Get pipeline specification
            try:
                pipeline_spec = get_pipeline(pipeline)
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1

            if pipeline_spec.provider_name in AGENTS:
                if harness_version is None:
                    raise ValueError("Coding agents require --harness_version")
                if pipeline_name_override is not None and pipeline_name_override != pipeline:
                    raise ValueError("Register a new coding-agent pipeline to change the name")
                pipeline_spec = pipeline_spec.model_copy(
                    update={"config": {**pipeline_spec.config, HARNESS_VERSION: harness_version}},
                )
                output_dir = output_dir / "isolated"
            elif harness_version is not None:
                raise ValueError("--harness_version requires a coding-agent pipeline")

            actual_output_dir = output_dir / (pipeline_name_override or pipeline_spec.pipeline_name)
            if harness_version is None and (actual_output_dir / "_agent.json").exists():
                raise ValueError("Cannot mix direct and isolated results. Use a fresh output directory.")
            if pipeline_name_override:
                pipeline_spec = pipeline_spec.model_copy(update={"pipeline_name": pipeline_name_override})

            product_type_enum = pipeline_spec.product_type
            if product_type_enum != ProductType.EXTRACT:
                raise ValueError(f"Pipeline '{pipeline_spec.pipeline_name}' is not an Extract pipeline.")

            test_cases = load_test_cases(
                root_dir=test_cases_dir,
                product_type=ProductType.EXTRACT.value,
            )

            # Filter by group if specified
            if group:
                original_count = len(test_cases)
                test_cases = [tc for tc in test_cases if tc.group == group]
                if not test_cases:
                    print(
                        f"No test cases found in group '{group}' in {test_cases_dir}",
                        file=sys.stderr,
                    )
                    return 1
                print(f"Filtered to {len(test_cases)} test cases in group '{group}' (from {original_count} total)")
            else:
                if not test_cases:
                    print(f"No test cases found in {test_cases_dir}", file=sys.stderr)
                    return 1

            print(f"Loaded {len(test_cases)} test cases from {test_cases_dir}")
            if shuffle_seed is not None:
                if type(shuffle_seed) is not int:
                    raise ValueError("shuffle_seed must be an integer")
                test_cases = sorted(test_cases, key=lambda case: case.test_id)
                random.Random(shuffle_seed).shuffle(test_cases)

            # Create provider
            try:
                provider_instance = create_provider(pipeline_spec)
                check_run_dependencies(
                    provider_instance,
                    pipeline_spec,
                    (case.file_path for case in test_cases),
                    max_concurrent_pages=max_concurrent_pages,
                )
            except Exception as e:
                print(
                    f"Error creating provider '{pipeline_spec.provider_name}': {e}",
                    file=sys.stderr,
                )
                return 1

            # Parse tags - handle both string (comma-separated) and tuple/list (from Fire)
            tags_list: list[str] = []
            if tags:
                if isinstance(tags, (list, tuple)):
                    # Fire may parse comma-separated values as tuple/list
                    tags_list = [str(t).strip() for t in tags if str(t).strip()]
                else:
                    # String with comma-separated values
                    tags_list = [t.strip() for t in tags.split(",") if t.strip()]

            # Create runner
            print(
                f"Creating InferenceRunner with max_concurrent={max_concurrent}, "
                f"per_file_timeout={f'{per_file_timeout}s' if per_file_timeout is not None else 'pipeline/default'}, "
                f"timeout_retries={timeout_retries}"
            )
            runner = InferenceRunner(
                provider=provider_instance,
                pipeline=pipeline_spec,
                output_dir=actual_output_dir,
                max_concurrent=max_concurrent,
                max_concurrent_pages=max_concurrent_pages,
                save_raw=save_raw,
                save_normalized=save_normalized,
                force=force,
                use_rich=not (verbose or no_rich),  # Disable Rich if verbose or no_rich flag is set
                tags=tags_list,
                per_file_timeout=per_file_timeout,
                timeout_retries=timeout_retries,
            )

            with ExitStack() as resources:
                if isinstance(provider_instance, CodingAgentProvider):
                    resources.enter_context(provider_instance.install(pipeline_spec, actual_output_dir))

                (actual_output_dir / "_submission_order.json").write_text(
                    json.dumps(
                        {
                            "shuffle_seed": shuffle_seed,
                            "example_ids": [case.test_id for case in test_cases],
                        },
                        indent=2,
                    )
                    + "\n"
                )

                # Run inference on test cases
                # When max_concurrent is 1, use sync method directly to avoid async overhead
                if max_concurrent == 1 and max_concurrent_pages is None:
                    summary = runner._run_test_cases_sync(test_cases, product_type_enum, test_cases_dir)
                else:
                    summary = asyncio.run(runner.run_test_cases(test_cases, product_type_enum, test_cases_dir))

                # Shutdown the thread pool to prevent zombie threads from blocking exit.
                # When per-file timeouts fire, the underlying threads keep running
                # (Python threads can't be interrupted). Without this, the atexit handler
                # waits forever for those zombie threads to finish.
                runner.shutdown()

            # Print summary
            print("\n" + "=" * 60)
            print("Inference Run Summary")
            print("=" * 60)
            print(f"Total:        {summary.total}")
            print(f"Successful:   {summary.successful}")
            print(f"Failed:       {summary.failed}")
            print(f"Skipped:      {summary.skipped}")
            print(f"Success Rate: {summary.success_rate:.2f}%")
            print(f"Avg Latency:  {summary.avg_latency_ms:.2f}ms")
            print(f"Output Dir:   {actual_output_dir}")
            print("=" * 60)

            if summary.errors:
                errors_file = actual_output_dir / "_errors.json"
                print(f"\n⚠️  {len(summary.errors)} error(s) occurred. See {errors_file}")
                # Print first few errors to console
                print("\nFirst few errors:")
                for i, error in enumerate(summary.errors[:3], 1):
                    example_id = error.get("example_id", "unknown")
                    error_msg = error.get("error", "Unknown error")
                    print(f"\n  {i}. {example_id}: {error_msg}")
                    if error.get("traceback"):
                        traceback_lines = error["traceback"].split("\n")
                        if len(traceback_lines) > 10:
                            print("    Traceback (last 5 lines):")
                            for line in traceback_lines[-5:]:
                                if line.strip():
                                    print(f"      {line}")
                        else:
                            print("    Traceback:")
                            for line in traceback_lines:
                                if line.strip():
                                    print(f"      {line}")
                if len(summary.errors) > 3:
                    remaining = len(summary.errors) - 3
                    print(f"\n  ... and {remaining} more error(s). See {errors_file} for full details.")

            # Return 0 (success) if at least some examples succeeded or all were
            # skipped (results already exist). Only return 1 if there were actual
            # failures with nothing to evaluate.
            exit_code = 0 if (summary.successful > 0 or (summary.failed == 0 and summary.skipped > 0)) else 1

            if force_exit_on_completion:
                # Force-exit to prevent zombie threads from blocking process shutdown.
                # When per-file timeouts fire, the underlying provider threads (e.g.,
                # stuck on Reducto API calls) keep running because Python threads can't
                # be interrupted. The ThreadPoolExecutor atexit handler would wait for
                # these threads forever. Since all results are already saved to disk,
                # os._exit() is safe here.
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(exit_code)
            return exit_code

        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\n\nInterrupted by user", file=sys.stderr)

            # Try to save and display partial results
            if "runner" in locals():
                runner.save_partial_results()
                partial_summary = runner.get_current_summary()
                if partial_summary and partial_summary.errors:
                    print(f"\n⚠️  {len(partial_summary.errors)} error(s) before interrupt:")
                    for i, error in enumerate(partial_summary.errors[:5], 1):
                        example_id = error.get("example_id", "unknown")
                        error_msg = error.get("error", "Unknown error")
                        print(f"\n  {i}. {example_id}: {error_msg}")
                        if error.get("traceback"):
                            traceback_lines = error["traceback"].split("\n")
                            print("    Traceback (last 3 lines):")
                            for line in traceback_lines[-3:]:
                                if line.strip():
                                    print(f"      {line}")
                    if len(partial_summary.errors) > 5:
                        remaining = len(partial_summary.errors) - 5
                        errors_file = actual_output_dir / "_errors.json"
                        print(f"\n  ... and {remaining} more. See {errors_file}")

            return 130
        except Exception as e:
            print(f"Unexpected error: {e}", file=sys.stderr)
            import traceback

            traceback.print_exc()
            return 1

    def renormalize(
        self,
        output_dir: str | Path,
        pipeline_name: str | None = None,
        force: bool = False,
    ) -> int:
        """
        Re-normalize existing raw inference results.

        This is useful when the normalization logic has changed but you don't want
        to rerun the expensive inference step.

        Args:
            output_dir: Directory containing raw results (.raw.json files)
            pipeline_name: Pipeline name (auto-detected from metadata if not provided)
            force: Force re-normalization even if normalized results exist

        Returns:
            Exit code (0 for success, non-zero for failure)
        """
        return renormalize_results(Path(output_dir), pipeline_name, force)


def main() -> int:
    """Main entry point."""
    cli = InferenceCLI()
    result = fire.Fire(cli)
    # Fire returns the result of the called method
    # If it's an integer (exit code), use it; otherwise default to 0
    if isinstance(result, int):
        return result
    return 0


if __name__ == "__main__":
    sys.exit(main())
