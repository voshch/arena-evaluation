import argparse
import contextlib
import os
import pathlib
import re
import sys
from collections.abc import Mapping

import polars as pl
import polars.exceptions

from arena_evaluation.analytics.catalog import BenchmarkCatalog
from arena_evaluation.analytics.queries import QueryCatalog, QueryDeclaration
from arena_evaluation.analytics.sql_engine import PolarsSQLEngine, validate_readonly_sql
from arena_evaluation.presentation.exports import export_frame
from arena_evaluation.storage.data_root import shown_path
from arena_evaluation.storage.star_schema import has_fact_tables, has_star_schema

_PATH_ARG_SUBDIRS: dict[str, tuple[str, ...]] = {
    "run_dir": ("recordings", "recording"),
    "benchmark_dir": ("benchmarks", "benchmark"),
}


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    search_roots = []

    arena_data_dir_env = os.environ.get("ARENA_DATA_DIR")
    if arena_data_dir_env:
        search_roots.append(pathlib.Path(arena_data_dir_env))

    cwd = pathlib.Path.cwd()
    search_roots.append(cwd / "data")

    for parent in cwd.parents:
        data_candidate = parent / "data"
        if data_candidate.is_dir():
            search_roots.append(data_candidate)

    try:
        from ament_index_python.packages import get_package_share_directory

        pkg_data = pathlib.Path(get_package_share_directory("arena_evaluation")) / "data"
        if pkg_data.is_dir():
            search_roots.append(pkg_data)
    except Exception:
        pass

    unique_search_roots = []
    seen = set()
    for root in search_roots:
        resolved_root = root.resolve()
        if resolved_root not in seen and resolved_root.is_dir():
            seen.add(resolved_root)
            unique_search_roots.append(resolved_root)

    def _resolve_single_path(p: pathlib.Path, subdirs: tuple[str, ...]) -> pathlib.Path:
        if p.exists():
            return p.resolve()
        for root in unique_search_roots:
            for sub in subdirs:
                candidate = root / sub / p
                if candidate.is_dir():
                    return candidate.resolve()
        return p

    for dest, value in list(vars(args).items()):
        subdirs = _PATH_ARG_SUBDIRS.get(dest)
        if subdirs is None or value is None:
            continue
        if isinstance(value, list):
            setattr(args, dest, [_resolve_single_path(p, subdirs) for p in value])
        else:
            setattr(args, dest, _resolve_single_path(value, subdirs))

    return args


def _validate_config(path: pathlib.Path, kind: str) -> tuple[str, tuple[str, ...]]:
    """Parse one suite or contest bundle; return its name and the suite stages without an explicit seed."""
    import yaml

    from arena_evaluation.benchmark.config import Contest, Suite

    config_path = path / f"{kind}.yaml" if path.is_dir() else path
    if not config_path.is_file():
        raise ValueError(f"{path}: no {kind}.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    name = config_path.parent.name if config_path.name == f"{kind}.yaml" else config_path.stem
    if kind == "contest":
        return Contest.parse(name, data).name, ()
    if not isinstance(data, dict) or not isinstance(data.get("stages"), list):
        raise ValueError(f"{config_path}: a suite needs a mapping with a stages list")
    if not all(isinstance(stage, dict) for stage in data["stages"]):
        raise ValueError(f"{config_path}: every suite stage must be a mapping")
    suite = Suite.parse(name, data)
    return suite.name, tuple(stage.name for stage in suite.stages if stage.seed is None)


def _main_impl(argv: list[str] | None = None) -> int | None:
    parser = argparse.ArgumentParser(
        description="Arena Evaluation Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single episodes (any episode_NNN directory of a benchmark):
  evaluation process --run-dir /opt/arena_ws/data/benchmarks/my_benchmark/episodes/episode_004

  # Process all runs in a benchmark:
  evaluation process --benchmark-dir /opt/arena_ws/data/my_benchmark

  # Full pipeline (process + report) for a benchmark:
  evaluation run --benchmark-dir /opt/arena_ws/data/my_benchmark

  # Generate report from multiple already-processed benchmarks:
  evaluation report --benchmark-dir /opt/arena_ws/data/bench1 /opt/arena_ws/data/bench2 --output-dir ./merged_report

  # With no input dir, operate on the most recent benchmark under $ARENA_DATA_DIR/benchmarks:
  evaluation run

  # Migrate a run recorded before the native layout, one episode folder at a time:
  evaluation migrate /opt/arena_ws/data/benchmarks/my_benchmark

  # Check a suite or contest definition without running it:
  evaluation validate --suite configs/suites/basic
""",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    parser.set_defaults(run_dir=None, list_manifests=False)

    run_parent = argparse.ArgumentParser(add_help=False)
    run_group = run_parent.add_mutually_exclusive_group(required=False)
    run_group.add_argument(
        "--benchmark-dir",
        type=pathlib.Path,
        nargs="+",
        metavar="DIR",
        help="Path to one or more benchmark root directories (contains multiple planner/stage runs)",
    )
    run_group.add_argument(
        "--run-dir",
        type=pathlib.Path,
        nargs="+",
        metavar="DIR",
        help="Path to one or more episode directories (episode_NNN with episode_NNN.yaml and the MCAP). process and extract handle each alone, report and plot merge their Star Schema tables",
    )
    run_parent.add_argument(
        "--output-dir",
        type=pathlib.Path,
        metavar="DIR",
        help="Optional path to output directory for reports and plots. Defaults to the first input directory.",
    )
    run_parent.add_argument(
        "--profile",
        action="store_true",
        help="Enable resource profiling. Writes pipeline_profile.yaml with per-phase CPU, GPU, RAM, and duration stats.",
    )
    run_parent.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="Number of worker processes for parallel extraction and processing (-1 = auto-detect CPU count).",
    )
    run_parent.add_argument(
        "--report-manifest",
        type=str,
        default=None,
        metavar="NAME|PATH|{...}",
        help="Report manifest: a name from configs/reports/, a path to a YAML file, or inline {...} YAML. Used by run/report/plot; ignored otherwise.",
    )
    run_parent.add_argument(
        "--list-manifests",
        action="store_true",
        help="List the available named report manifests and exit.",
    )
    run_parent.add_argument(
        "--export",
        action="append",
        choices=("svg", "pdf", "latex", "csv", "parquet"),
        default=None,
        help=("Also export approved figures as SVG/PDF, approved tables as CSV/Parquet, and/or approved tables and figures as LaTeX (plus per-table .tex snippets). Repeatable."),
    )
    run_parent.add_argument(
        "--generate-gifs",
        action="store_true",
        help=("Render each trajectory or animation plot's GIF side artefact during the report build."),
    )
    run_parent.set_defaults(force_extract=False, force_process=False, tables_only=False)

    subparsers.add_parser(
        "extract",
        parents=[run_parent],
        help="Layer 1: Extract topics from MCAP into fast Parquet files (cache).",
    )
    run_parser = subparsers.add_parser(
        "run",
        parents=[run_parent],
        help="Full pipeline: Extract MCAP (cached by default) -> Process -> Parquet -> HTML report.",
    )
    run_parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of MCAP files, overwriting the topic cache and any migration backfill in it.",
    )
    process_parser = subparsers.add_parser(
        "process",
        parents=[run_parent],
        help="Layer 2: Compute metrics and write the Star Schema tables (uses cached extraction by default).",
    )
    process_parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of MCAP files, overwriting the topic cache.",
    )
    process_parser.add_argument(
        "--force-process",
        action="store_true",
        help="Recompute a run whose Star Schema tables already carry the current layout stamp.",
    )
    report_parser = subparsers.add_parser(
        "report",
        parents=[run_parent],
        help="Layer 5: Generate an interactive HTML report (or table-only exports) from the existing Star Schema tables.",
    )
    report_parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Resolve and export only type: table blocks (skips HTML and static/interactive figure rendering).",
    )
    subparsers.add_parser(
        "plot",
        parents=[run_parent],
        help="Layer 5: Generate static PNG plots only (no HTML report).",
    )

    query_parser = subparsers.add_parser(
        "query",
        help="Execute a stored query or read-only SQL statement against a benchmark and export to CSV, Parquet, or standalone LaTeX.",
    )
    query_parser.add_argument(
        "--benchmark-dir",
        type=pathlib.Path,
        nargs="+",
        metavar="DIR",
        help="Path to one or more benchmark root directories (defaults to latest under $ARENA_DATA_DIR/benchmarks).",
    )
    query_src = query_parser.add_mutually_exclusive_group(required=True)
    query_src.add_argument(
        "--stored-query",
        type=str,
        metavar="NAME",
        help="Name of a stored query declaration under configs/queries/ or the run's analysis/queries/.",
    )
    query_src.add_argument(
        "--sql",
        type=str,
        metavar="SQL|PATH",
        help="Read-only SELECT/WITH SQL string or path to a .sql file.",
    )
    query_parser.add_argument(
        "--param",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Query parameter binding (repeatable).",
    )
    query_parser.add_argument(
        "--export",
        action="append",
        choices=("csv", "parquet", "latex"),
        default=None,
        help="Export format (repeatable; defaults to parquet).",
    )
    query_parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        metavar="DIR",
        help="Destination directory for exported files (default: <benchmark>/analysis/exports).",
    )
    query_parser.add_argument(
        "--name",
        type=str,
        default=None,
        metavar="STEM",
        help="Output filename stem without extension (default: stored query name or 'query').",
    )
    query_parser.add_argument(
        "--caption",
        type=str,
        default=None,
        help="Optional caption for standalone LaTeX table export.",
    )

    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Convert a run recorded before the native layout (old metadata and MCAP) to the current layout, in place.",
    )
    migrate_parser.add_argument(
        "run_dir",
        type=pathlib.Path,
        help="Run directory, or one episode folder, to migrate. A run directory is migrated episode by episode.",
    )
    migrate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what the migration would map without writing any metadata or table.",
    )
    migrate_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract and rewrite an episode even when its topics and metadata are already current.",
    )
    migrate_parser.add_argument(
        "--report",
        type=pathlib.Path,
        metavar="PATH",
        help="Where to write migration_report.yaml (default: <run>/migration_report.yaml).",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Check a suite or contest definition without running it.",
    )
    validate_group = validate_parser.add_mutually_exclusive_group(required=True)
    validate_group.add_argument(
        "--suite",
        type=pathlib.Path,
        metavar="FILE",
        help="Suite bundle directory or suite.yaml to validate.",
    )
    validate_group.add_argument(
        "--contest",
        type=pathlib.Path,
        metavar="FILE",
        help="Contest bundle directory or contest.yaml to validate.",
    )

    from arena_evaluation.cli_acoustic import add_acoustic_commands

    add_acoustic_commands(subparsers)

    perception = subparsers.add_parser("perception", help="People perception (perceived_peds) against the simulator's pedestrians, per contestant.")
    perception.add_argument("--benchmark-dir", type=pathlib.Path, required=True, metavar="DIR", help="Benchmark run directory holding episodes/.")
    perception.add_argument("--output-dir", type=pathlib.Path, metavar="DIR", help="Where to write the report (default: <benchmark>/analysis/perception).")
    perception.add_argument("--videos", action="store_true", help="Also write a top-down video of each stage's first episode per contestant (<stage>_<contestant>.mp4).")

    args = parser.parse_args(argv)

    if args.list_manifests:
        from arena_evaluation.presentation.manifest_registry import available_manifests

        print("Available report manifests:")
        for name in available_manifests():
            print(f"  - {name}")
        return 0

    args = resolve_paths(args)

    if args.command == "validate":
        kind = "suite" if args.suite is not None else "contest"
        config_path = args.suite if args.suite is not None else args.contest
        try:
            name, seedless = _validate_config(config_path, kind)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        if seedless:
            print(
                f"warning: {len(seedless)} stage(s) without an explicit seed: {', '.join(seedless)}",
                file=sys.stderr,
            )
        print(f"valid {kind}: {name}")
        return 0

    if args.command == "migrate":
        from arena_evaluation.ingestion.migrate import (
            MigrationError,
            migrate_benchmark,
        )

        try:
            report = migrate_benchmark(
                args.run_dir,
                dry_run=args.dry_run,
                force=args.force,
                report_path=args.report,
            )
        except MigrationError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        if report.failures:
            print(f"Error: {report.failure_message()}", file=sys.stderr)
            return 1
        migrated = sum(1 for episode in report.episodes if episode.migrated)
        verb = "Would migrate" if args.dry_run else "Migrated"
        print(f"{verb} {migrated} episode folder(s) to the native layout")
        return 0

    # acoustic subcommand handler
    if args.command == "acoustic":
        from arena_evaluation.cli_acoustic import handle_acoustic

        handle_acoustic(args)
        return 0

    if args.command == "query":
        return _run_query_command(args)

    if args.command == "perception":
        from arena_evaluation.perception.report import run  # needs ROS for the bags, like acoustic

        run(args.benchmark_dir, args.output_dir, videos=args.videos)
        return 0

    if args.benchmark_dir is None and args.run_dir is None:
        from arena_evaluation.storage.data_root import latest_benchmark

        latest = latest_benchmark()
        if latest is None:
            print("Error: No input directory given and no benchmark runs found.")
            sys.exit(1)
        print(f"Using latest benchmark: {latest}")
        args.benchmark_dir = [latest]

    target_dirs = args.benchmark_dir or args.run_dir
    assert target_dirs is not None
    if isinstance(target_dirs, pathlib.Path):
        target_dirs = [target_dirs]

    for d in target_dirs:
        if not d.exists() or not d.is_dir():
            print(f"Error: directory does not exist: {d}")
            sys.exit(1)

    profiler = None
    if args.profile:
        from arena_evaluation.benchmark.profiler import PipelineProfiler as _PP

        output_dir = args.output_dir or target_dirs[0]
        profiler = _PP(output_dir=output_dir, sample_hz=2.0)

    failed: list[pathlib.Path] = []
    if args.command in ("extract", "run", "process"):
        from arena_evaluation.processing.pipeline import ProcessingPipeline
        from arena_evaluation.storage.folder_manager import FolderManager

        force_extract = args.force_extract

        if args.run_dir:
            for run_dir in args.run_dir:
                fm = FolderManager(data_root=run_dir.parent)
                pipeline = ProcessingPipeline(fm, profiler=profiler, workers=args.workers)

                if args.command == "extract":
                    print(f"Extracting single run: {run_dir}")
                    pipeline.extract_run_dir(run_dir)
                else:
                    print(f"Processing single run: {run_dir}")
                    out = pipeline.process_run_dir(
                        run_dir,
                        force_extract=force_extract,
                        force_process=args.force_process,
                    )
                    if out:
                        print(f"Star Schema tables written to: {shown_path(out)}")
                    else:
                        print(f"Processing failed for {run_dir} - see errors above.")
                        failed.append(run_dir)

        else:
            for benchmark_dir in target_dirs:
                fm = FolderManager(data_root=benchmark_dir.parent)
                pipeline = ProcessingPipeline(fm, profiler=profiler, workers=args.workers)

                if args.command == "extract":
                    print(f"Extracting benchmark: {benchmark_dir.name}")
                    pipeline.extract_benchmark(benchmark_dir.name)
                else:
                    print(f"Processing benchmark: {benchmark_dir.name}")
                    out = pipeline.process_benchmark(
                        benchmark_dir.name,
                        force_extract=force_extract,
                        force_process=args.force_process,
                    )
                    if out:
                        print(f"Star Schema tables written to: {shown_path(out)}")
                    else:
                        print(f"Processing failed for {benchmark_dir} - no Star Schema tables written.")
                        failed.append(benchmark_dir)

    if args.command in ("run", "report", "plot"):
        output_dir = args.output_dir
        if not output_dir:
            output_dir = target_dirs[0]

        from arena_evaluation.presentation.manifest_registry import resolve_manifest
        from arena_evaluation.presentation.report_builder import ReportBuilder

        manifest_obj = resolve_manifest(args.report_manifest, benchmark_dir=target_dirs[0])

        print(f"Building report/plots from {len(target_dirs)} sources into: {shown_path(output_dir)}")
        _ctx = profiler.phase("report") if profiler else contextlib.nullcontext()
        with _ctx:
            requested_exports = tuple(args.export or ())
            table_formats = tuple(dict.fromkeys(name for name in requested_exports if name in ("csv", "parquet", "latex")))
            builder = ReportBuilder.from_dirs(
                target_dirs,
                output_dir=output_dir,
                manifest=manifest_obj,
                generate_gifs=args.generate_gifs,
                vector_formats=tuple(name for name in requested_exports if name in ("svg", "pdf")),
            )
            if args.tables_only:
                table_failures = builder.build_tables().checks.failures
                for failure in table_failures:
                    print(f"Error: table {failure.plot_id!r} not exported ({failure.stage.value}): {failure.detail}", file=sys.stderr)
                try:
                    exported_tables = builder.export_tables(formats=table_formats or ("parquet",))
                except (RuntimeError, ValueError) as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
                print(f"Exported {len(exported_tables.tables)} table(s) to {shown_path(exported_tables.output_dir)}")
                if table_failures:
                    return 1
            else:
                builder.build()
                if "latex" in requested_exports:
                    latex = builder.export_latex(builder.output_dir / "report.tex")
                    print(f"Exported {len(latex.tables)} table(s) and {len(latex.figures)} figure(s) to {shown_path(latex.path)}")
                if table_formats:
                    try:
                        exported_tables = builder.export_tables(formats=table_formats)
                    except (RuntimeError, ValueError) as exc:
                        print(f"No table files exported: {exc}", file=sys.stderr)
                    else:
                        print(f"Exported {len(exported_tables.tables)} table(s) to {shown_path(exported_tables.output_dir)}")
                print(f"Report written to: {shown_path(builder.report_path)}")

    if profiler is not None:
        profiler.write_summary()
    return 1 if failed else 0


def _typed_param(value: str, declared: object) -> str | int | float | bool:
    """The value a ``--param`` string spells, kept as text for a parameter declared ``string``."""
    if isinstance(declared, Mapping) and declared.get("type") == "string":
        return value
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?(\d+\.\d*|\.?\d+)([eE][+-]?\d+)?", value):
        return float(value)
    return {"true": True, "false": False}.get(value.lower(), value)


def _parse_cli_params(raw_params: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_params or []:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}; expected KEY=VALUE.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --param {item!r}; parameter key cannot be empty.")
        parsed[key] = value
    return parsed


def _run_query_command(args: argparse.Namespace) -> int:
    benchmark_dirs = args.benchmark_dir
    if not benchmark_dirs:
        from arena_evaluation.storage.data_root import latest_benchmark

        latest = latest_benchmark()
        if latest is None:
            print("Error: No input directory given and no benchmark runs found.", file=sys.stderr)
            return 1
        benchmark_dirs = [latest]

    for d in benchmark_dirs:
        if not d.exists() or not d.is_dir():
            print(f"Error: directory does not exist: {d}", file=sys.stderr)
            return 1
        if not has_star_schema(d):
            print(f"Error: benchmark {d} has no Star Schema tables.", file=sys.stderr)
            return 1

    try:
        params = _parse_cli_params(args.param)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    first_dir = benchmark_dirs[0]
    try:
        if args.stored_query is not None:
            decl = QueryCatalog(run_dir=first_dir).get_query(args.stored_query)
            sql_text = decl.render_sql({key: _typed_param(value, decl.parameters.get(key)) for key, value in params.items()})
            default_stem = decl.name
            default_caption = decl.title or decl.name
        else:
            raw_sql = str(args.sql)
            sql_path = pathlib.Path(raw_sql) if raw_sql.endswith(".sql") else None
            sql_source = sql_path.read_text(encoding="utf-8") if sql_path is not None else raw_sql
            if params:
                values = {key: _typed_param(value, None) for key, value in params.items()}
                sql_text = QueryDeclaration(name="ad_hoc", description="", sql=sql_source, parameters=values).render_sql()
            else:
                sql_text = validate_readonly_sql(sql_source)
            default_stem = sql_path.stem if sql_path is not None else "query"
            default_caption = args.name or default_stem

        frames: list[pl.DataFrame] = []
        for bench_dir in benchmark_dirs:
            catalog = BenchmarkCatalog.open(bench_dir)
            engine = PolarsSQLEngine(catalog)
            if not has_fact_tables(bench_dir):
                if engine.reads_fact_tables(sql_text):
                    raise ValueError(f"benchmark {bench_dir} has no fact_* tables, which this query reads; run `arena evaluation process` first.")
                print(f"Warning: benchmark {bench_dir} has no fact_* tables, so only its dimension and telemetry tables hold data. `arena evaluation process` adds the metrics.", file=sys.stderr)
            df = engine.query(sql_text)
            if len(benchmark_dirs) > 1:
                df = df.with_columns(pl.lit(bench_dir.name).alias("run"))
            frames.append(df)
        result_df = frames[0] if len(frames) == 1 else pl.concat(frames, how="diagonal_relaxed")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, polars.exceptions.PolarsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    formats = tuple(dict.fromkeys(args.export or ("parquet",)))
    out_dir = args.output_dir or (first_dir / "analysis" / "exports")
    stem = args.name or default_stem
    caption = args.caption if args.caption is not None else default_caption
    extensions = {"csv": ".csv", "parquet": ".parquet", "latex": ".tex"}

    try:
        for fmt in formats:
            target = out_dir / f"{stem}{extensions[fmt]}"
            exported = export_frame(result_df, target, fmt, caption=caption)
            print(f"Exported {exported.row_count} row(s) to {shown_path(exported.path)}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def main():
    try:
        sys.exit(_main_impl() or 0)
    except KeyboardInterrupt:
        print("\n\nEvaluation cancelled by user (Ctrl+C). Exiting.\n", flush=True)
        sys.exit(130)


if __name__ == "__main__":
    main()
