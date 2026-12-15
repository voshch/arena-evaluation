"""Contract, integration, and system tests for table-only report exports and CLI/MCP query exports (BENCH3-25)."""

from __future__ import annotations

import contextlib
import os
import pathlib
from collections.abc import Iterator

import polars as pl
import pytest
from star_benchmark import write_benchmark

from arena_evaluation.cli import _main_impl
from arena_evaluation.presentation.exports import export_frame
from arena_evaluation.presentation.report_builder import ReportBuilder
from arena_evaluation.presentation.viz_manifest import (
    PlotChannels,
    PlotDataSpec,
    PlotSpec,
    VizManifest,
)

_BENCH_ROWS: list[dict[str, object]] = [
    {"episode_id": 0, "planner": "dwb", "success": True, "energy_total_wh": 10.0, "path_length_m": 20.0},
    {"episode_id": 1, "planner": "dwb", "success": False, "energy_total_wh": 14.0, "path_length_m": 28.0},
    {"episode_id": 2, "planner": "rpp", "success": True, "energy_total_wh": 12.0, "path_length_m": 24.0},
    {"episode_id": 3, "planner": None, "success": True, "energy_total_wh": 8.0, "path_length_m": 16.0},
]

_TABLES_MANIFEST_YAML = """\
name: bench3_tables
title: Bench3 Paper Tables
plots:
  - id: planner_summary
    title: Planner Summary
    type: table
    data:
      computation: group_summary
      params:
        metrics: [success, energy_total_wh]
        group_cols: [planner]
    channels:
      x: planner
      y: [metric, n, mean]
  - id: cte_energy_per_m
    title: Energy Per Metre (CTE)
    type: table
    data:
      query: |
        WITH ep AS (
          SELECT planner, energy_total_wh, path_length_m, success
          FROM v_episode_summary
        )
        SELECT
          planner,
          COUNT(*) AS episodes,
          AVG(energy_total_wh / NULLIF(path_length_m, 0.0)) AS energy_per_m
        FROM ep
        GROUP BY planner
        ORDER BY planner
    channels:
      x: planner
      y: [episodes, energy_per_m]
  - id: bar_should_be_skipped
    title: Bar Figure
    type: bar
    data:
      computation: group_summary
      params:
        metrics: [success]
        group_cols: [planner]
    channels:
      x: planner
      y: mean
"""


def _write_run(root: pathlib.Path, run_name: str = "run_bench3") -> pathlib.Path:
    bench_dir = root / "benchmarks" / run_name
    write_benchmark(bench_dir, _BENCH_ROWS)
    return bench_dir


def test_export_frame_csv_parquet_latex_and_nulls(tmp_path: pathlib.Path) -> None:
    """CT-01: export_frame preserves exact floats, NULL group keys, and escaped booktabs LaTeX; rejects bad inputs."""
    df = pl.DataFrame(
        {
            "local_planner": ["dwb", None],
            "energy_per_m": [0.123456789, None],
            "energy_per_m_null_reason": [None, "not_measurable"],
        }
    )

    csv_out = export_frame(df, tmp_path / "tbl.csv", "csv")
    pq_out = export_frame(df, tmp_path / "tbl.parquet", "parquet")
    tex_out = export_frame(df, tmp_path / "tbl.tex", "latex", caption="Energy_Table")

    assert csv_out.row_count == 2
    assert pq_out.row_count == 2
    assert tex_out.row_count == 2

    pq_loaded = pl.read_parquet(pq_out.path)
    assert pq_loaded.height == 2
    assert pq_loaded["local_planner"].null_count() == 1
    assert pq_loaded["energy_per_m"][0] == pytest.approx(0.123456789, abs=1e-12)

    csv_loaded = pl.read_csv(csv_out.path)
    assert csv_loaded.height == 2
    assert csv_loaded["local_planner"].null_count() == 1

    tex = tex_out.path.read_text(encoding="utf-8")
    assert "\\documentclass" not in tex
    assert "\\begin{table}" in tex and "\\end{table}" in tex
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    assert "local\\_planner" in tex
    assert "not\\_measurable" in tex
    assert "NULL" in tex

    with pytest.raises(ValueError, match="unknown table export format"):
        export_frame(df, tmp_path / "bad.xlsx", "xlsx")
    assert not (tmp_path / "bad.xlsx").exists()

    with pytest.raises(ValueError, match="zero columns"):
        export_frame(pl.DataFrame(), tmp_path / "empty.csv", "csv")
    assert not (tmp_path / "empty.csv").exists()


def test_report_builder_tables_only_exports_individual_files(tmp_path: pathlib.Path) -> None:
    """CT-02: build_tables() skips HTML/PNG and export_tables() emits individual files for approved tables only."""
    bench_dir = _write_run(tmp_path)
    manifest = VizManifest(
        name="tables_check",
        title="Tables Check",
        plots=[
            PlotSpec(
                id="ok_table",
                type="table",
                title="OK Table",
                data=PlotDataSpec(
                    computation="group_summary",
                    params={"metrics": ["success"], "group_cols": ["planner"]},
                ),
                channels=PlotChannels(x="planner", y=["metric", "n", "mean"]),
            ),
            PlotSpec(
                id="bad_table",
                type="table",
                title="Bad Table",
                data=PlotDataSpec(source="v_episode_summary"),
                channels=PlotChannels(x="planner", y=["nonexistent_column"]),
            ),
            PlotSpec(
                id="bar_plot",
                type="bar",
                title="Skipped Bar",
                data=PlotDataSpec(
                    computation="group_summary",
                    params={"metrics": ["success"], "group_cols": ["planner"]},
                ),
                channels=PlotChannels(x="planner", y="mean"),
            ),
        ],
    )
    builder = ReportBuilder(bench_dir, output_dir=tmp_path / "out", manifest=manifest)

    with pytest.raises(RuntimeError, match="must be built"):
        builder.export_tables()

    result = builder.build_tables()
    assert result.checks.plots_total == 2
    assert result.checks.failed_count == 1
    assert not builder.report_path.exists()
    assert not builder.plots_dir.exists()

    exported = builder.export_tables(formats=("csv", "parquet", "latex"))
    assert exported.tables == ("ok_table",)
    assert len(exported.paths_by_format["csv"]) == 1
    assert len(exported.paths_by_format["parquet"]) == 1
    assert len(exported.paths_by_format["latex"]) == 1

    tex = exported.paths_by_format["latex"][0].read_text(encoding="utf-8")
    assert "\\documentclass" not in tex
    assert "\\begin{table}" in tex
    assert "bad_table" not in [p.stem for p in exported.paths_by_format["csv"]]


def test_cli_query_export_stored_and_adhoc_sql(tmp_path: pathlib.Path) -> None:
    """CT-03: evaluation query exports ad-hoc WITH CTE SQL (with NULL group) and rejects mutating/unknown queries."""
    bench_dir = _write_run(tmp_path)
    out_dir = tmp_path / "query_out"

    sql = "WITH ep AS (SELECT planner, energy_total_wh FROM v_episode_summary) SELECT planner, COUNT(*) AS n, AVG(energy_total_wh) AS mean_energy FROM ep GROUP BY planner ORDER BY planner"
    rc = _main_impl(
        [
            "query",
            "--benchmark-dir",
            str(bench_dir),
            "--sql",
            sql,
            "--name",
            "energy_by_planner",
            "--export",
            "csv",
            "--export",
            "parquet",
            "--export",
            "latex",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    pq = pl.read_parquet(out_dir / "energy_by_planner.parquet")
    assert pq.height == 3  # dwb, rpp, NULL
    assert pq["planner"].null_count() == 1
    dwb_mean = pq.filter(pl.col("planner") == "dwb")["mean_energy"][0]
    assert dwb_mean == pytest.approx(12.0, abs=1e-12)
    assert (out_dir / "energy_by_planner.csv").is_file()
    tex = (out_dir / "energy_by_planner.tex").read_text(encoding="utf-8")
    assert "\\toprule" in tex and "NULL" in tex

    bad_out = tmp_path / "bad_out"
    rc_mut = _main_impl(
        [
            "query",
            "--benchmark-dir",
            str(bench_dir),
            "--sql",
            "DELETE FROM v_episode_summary",
            "--output-dir",
            str(bad_out),
        ]
    )
    assert rc_mut != 0
    assert not bad_out.exists()

    rc_missing = _main_impl(
        [
            "query",
            "--benchmark-dir",
            str(bench_dir),
            "--stored-query",
            "does_not_exist_query",
            "--output-dir",
            str(bad_out),
        ]
    )
    assert rc_missing != 0
    assert not bad_out.exists()


def test_cli_report_tables_only_end_to_end(tmp_path: pathlib.Path) -> None:
    """IT-01 / ST-01: evaluation report --tables-only regenerates all manifest tables cleanly with zero HTML/PNGs."""
    bench_dir = _write_run(tmp_path)
    manifest_path = tmp_path / "bench3_tables.yaml"
    manifest_path.write_text(_TABLES_MANIFEST_YAML, encoding="utf-8")
    out_dir = tmp_path / "report_out"

    rc = _main_impl(
        [
            "report",
            "--benchmark-dir",
            str(bench_dir),
            "--output-dir",
            str(out_dir),
            "--report-manifest",
            str(manifest_path),
            "--tables-only",
            "--export",
            "csv",
            "--export",
            "parquet",
            "--export",
            "latex",
        ]
    )
    assert rc == 0

    report_dir = out_dir / "reports" / "bench3_tables"
    assert not (report_dir / "report.html").exists()
    assert not (report_dir / "plots").exists()

    tables_dir = report_dir / "exports" / "tables"
    for table_id in ("planner_summary", "cte_energy_per_m"):
        assert (tables_dir / f"{table_id}.csv").is_file()
        assert (tables_dir / f"{table_id}.parquet").is_file()
        tex = (tables_dir / f"{table_id}.tex").read_text(encoding="utf-8")
        assert "\\documentclass" not in tex
        assert "\\begin{table}" in tex and "\\toprule" in tex

    assert not (tables_dir / "bar_should_be_skipped.csv").exists()

    cte_df = pl.read_parquet(tables_dir / "cte_energy_per_m.parquet")
    assert cte_df.height == 3  # dwb, rpp, NULL preserved
    assert cte_df["planner"].null_count() == 1
    assert cte_df.filter(pl.col("planner") == "dwb")["energy_per_m"][0] == pytest.approx(0.5, abs=1e-12)


@contextlib.contextmanager
def _arena_data_dir(root: pathlib.Path) -> Iterator[None]:
    previous = os.environ.get("ARENA_DATA_DIR")
    os.environ["ARENA_DATA_DIR"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("ARENA_DATA_DIR", None)
        else:
            os.environ["ARENA_DATA_DIR"] = previous


def test_mcp_evaluation_query_export_contract(tmp_path: pathlib.Path) -> None:
    """CT-04 / ST-02: evaluation_query_export writes inside analysis/exports/, preserves NULLs, and enforces safety."""
    pytest.importorskip("arena_mcp")
    from arena_mcp.core import ToolError

    from arena_evaluation.mcp.query import evaluation_query_export
    from arena_evaluation.mcp.roles import ROLES

    assert "evaluation_query_export" in ROLES["analyst"]["tools"]
    assert "evaluation_query_export" in ROLES["reporter"]["tools"]

    bench_dir = _write_run(tmp_path, "mcp_bench")
    with _arena_data_dir(tmp_path):
        res = evaluation_query_export(
            run_id="mcp_bench",
            query="SELECT planner, COUNT(*) AS episodes FROM v_episode_summary GROUP BY planner ORDER BY planner",
            name="planner_counts",
            formats=["csv", "parquet", "latex"],
        )
        assert res["run_id"] == "mcp_bench"
        assert res["row_count"] == 3
        assert set(res["export_paths"]) == {"csv", "parquet", "latex"}

        for fmt, raw_path in res["export_paths"].items():
            path = pathlib.Path(raw_path)
            assert path.is_file()
            assert path.resolve().is_relative_to((bench_dir / "analysis" / "exports").resolve())
            if fmt == "parquet":
                loaded = pl.read_parquet(path)
                assert loaded["planner"].null_count() == 1

        assert (bench_dir / "analysis" / "exports" / "planner_counts.meta.yaml").is_file()

        with pytest.raises(ToolError):
            evaluation_query_export(run_id="mcp_bench", query="SELECT 1 AS x", name="../escape")

        with pytest.raises(ToolError):
            evaluation_query_export(run_id="mcp_bench")


def test_mcp_report_assemble_with_table_exports(tmp_path: pathlib.Path) -> None:
    """IT-02: evaluation_report_assemble supports csv, parquet, and per-table latex exports."""
    pytest.importorskip("arena_mcp")
    from arena_evaluation.mcp.reporting import (
        evaluation_report_assemble,
        evaluation_report_draft,
        evaluation_report_plot,
        evaluation_report_review,
    )

    _write_run(tmp_path, "mcp_report_bench")
    with _arena_data_dir(tmp_path):
        draft = evaluation_report_draft(run_id="mcp_report_bench", title="Stage 1 Tables")
        draft_id = draft["draft_id"]
        evaluation_report_plot(
            run_id="mcp_report_bench",
            draft_id=draft_id,
            plot={
                "id": "tbl_energy",
                "title": "Energy by Planner",
                "type": "table",
                "data": {
                    "computation": "group_summary",
                    "params": {"metrics": ["energy_total_wh"], "group_cols": ["planner"]},
                },
                "channels": {"x": "planner", "y": ["metric", "n", "mean"]},
            },
        )
        evaluation_report_review(
            run_id="mcp_report_bench",
            draft_id=draft_id,
            plot_id="tbl_energy",
            verdict="approved",
            reason="Verified against reference values.",
        )
        assembled = evaluation_report_assemble(
            run_id="mcp_report_bench",
            draft_id=draft_id,
            name="stage1_reviewed",
            exports=["csv", "parquet", "latex"],
        )

    assert assembled["complete"] is True
    export_paths: dict[str, list[str]] = assembled["export_paths"]
    assert len(export_paths["csv"]) == 1
    assert len(export_paths["parquet"]) == 1
    assert len(export_paths["latex"]) == 2  # combined .tex + individual table .tex
    assert any(p.endswith("tables/tbl_energy.tex") for p in export_paths["latex"])
    assert pathlib.Path(export_paths["parquet"][0]).is_file()
    assert pathlib.Path(export_paths["csv"][0]).is_file()
    assert os.path.isfile(str(assembled["report_path"]))


def test_default_format_is_parquet_and_latex_row_guard(tmp_path: pathlib.Path) -> None:
    """Default export format is parquet for CLI/MCP query, and oversized DataFrames refuse LaTeX export."""
    from arena_evaluation.cli import _main_impl
    from arena_evaluation.presentation.exports import MAX_LATEX_TABLE_ROWS, export_frame

    bench_dir = _write_run(tmp_path)
    out_dir = tmp_path / "default_fmt_out"
    rc = _main_impl(
        [
            "query",
            "--benchmark-dir",
            str(bench_dir),
            "--sql",
            "SELECT planner FROM v_episode_summary",
            "--name",
            "default_q",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "default_q.parquet").is_file()
    assert not (out_dir / "default_q.csv").exists()
    assert not (out_dir / "default_q.tex").exists()

    oversized = pl.DataFrame({"x": list(range(MAX_LATEX_TABLE_ROWS + 1))})
    with pytest.raises(ValueError, match="LaTeX export refuses"):
        _ = export_frame(oversized, tmp_path / "too_big.tex", "latex")


def test_an_extracted_run_exports_its_dimensions_and_refuses_fact_queries(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench_dir = _write_run(tmp_path)
    for table in bench_dir.glob("episodes/*/metrics/fact_*.parquet"):
        table.unlink()
    command = ["query", "--benchmark-dir", str(bench_dir), "--output-dir", str(tmp_path / "out"), "--name", "result", "--sql"]

    assert _main_impl([*command, "SELECT episode_id FROM dim_episodes"]) == 0
    assert pl.read_parquet(tmp_path / "out" / "result.parquet").height == len(_BENCH_ROWS)
    assert "Warning: " in capsys.readouterr().err
    for table in ("fact_episodes", "v_episode_summary"):
        assert _main_impl([*command, f"SELECT episode_id FROM {table}"]) == 1
        assert "has no fact_* tables" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("source", "params", "rows"),
    [
        (["--sql", "SELECT episode_id FROM fact_episodes WHERE episode_id >= :first"], ["first=2"], 2),
        (["--sql", "SELECT planner FROM dim_episodes WHERE planner = :planner"], ["planner=dwb"], 2),
        (["--sql", "SELECT " + ", ".join(f"episode_id AS c{i}" for i in range(60)) + " FROM dim_episodes"], [], 4),
        (["--stored-query", "near_miss_encounter_spikes"], ["max_clearance_m=0.5"], None),
    ],
    ids=["integer", "string", "sql_longer_than_a_file_name", "declared_float"],
)
def test_query_takes_typed_params_and_long_sql(tmp_path: pathlib.Path, source: list[str], params: list[str], rows: int | None) -> None:
    bench_dir = _write_run(tmp_path)
    flags = [flag for param in params for flag in ("--param", param)]

    assert _main_impl(["query", "--benchmark-dir", str(bench_dir), "--output-dir", str(tmp_path / "out"), "--name", "result", *source, *flags]) == 0

    frame = pl.read_parquet(tmp_path / "out" / "result.parquet")
    assert rows is None or frame.height == rows


def test_query_reports_a_wrong_param_type_and_a_nested_column(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench_dir = _write_run(tmp_path)
    command = ["query", "--benchmark-dir", str(bench_dir), "--output-dir", str(tmp_path / "out")]

    assert _main_impl([*command, "--stored-query", "telemetry_slice", "--param", "episode_id=first"]) == 1
    assert "expects type 'integer'" in capsys.readouterr().err
    assert _main_impl([*command, "--sql", "SELECT planner, ARRAY_AGG(episode_id) AS ids FROM dim_episodes GROUP BY planner", "--export", "csv"]) == 1
    assert "nested column(s) ['ids']" in capsys.readouterr().err


def test_tables_only_names_a_table_that_failed(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench_dir = _write_run(tmp_path)
    manifest = tmp_path / "tables.yaml"
    manifest.write_text(
        _TABLES_MANIFEST_YAML
        + """\
  - id: broken_table
    title: Broken Table
    type: table
    data:
      query: SELECT no_such_column FROM v_episode_summary
    channels:
      x: no_such_column
"""
    )

    assert _main_impl(["report", "--benchmark-dir", str(bench_dir), "--report-manifest", str(manifest), "--output-dir", str(tmp_path / "out"), "--tables-only"]) == 1

    assert "table 'broken_table' not exported" in capsys.readouterr().err
    assert (tmp_path / "out" / "reports" / "bench3_tables" / "exports" / "tables" / "planner_summary.parquet").is_file()


def test_cli_report_tables_only_no_tables_returns_nonzero_without_traceback(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """report --tables-only with zero table blocks exits cleanly with rc=1 and an error message."""
    from arena_evaluation.cli import _main_impl

    bench_dir = _write_run(tmp_path)
    manifest_path = tmp_path / "no_tables.yaml"
    manifest_path.write_text(
        "name: no_tables\ntitle: No Tables\nplots:\n  - id: bar_only\n    type: bar\n    data:\n      computation: group_summary\n      params:\n        metrics: [energy_total_wh]\n        group_cols: [planner]\n    channels:\n      x: planner\n      y: mean\n",
        encoding="utf-8",
    )
    rc = _main_impl(
        [
            "report",
            "--benchmark-dir",
            str(bench_dir),
            "--output-dir",
            str(tmp_path / "out_no_tables"),
            "--report-manifest",
            str(manifest_path),
            "--tables-only",
        ]
    )
    assert rc == 1
    assert "Error:" in capsys.readouterr().err


def test_mcp_query_and_export_warn_on_a_run_without_facts(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("arena_mcp")
    from arena_evaluation.mcp.query import evaluation_query, evaluation_query_export

    _write_run(tmp_path, "processed")
    extracted = _write_run(tmp_path, "extracted")
    for table in extracted.glob("episodes/*/metrics/fact_*.parquet"):
        table.unlink()
    sql = "SELECT episode_id FROM dim_episodes"
    with _arena_data_dir(tmp_path):
        assert "warnings" not in evaluation_query(run_id="processed", query=sql)
        assert "warnings" not in evaluation_query_export(run_id="processed", query=sql)
        for result in (evaluation_query(run_id="extracted", query=sql), evaluation_query_export(run_id="extracted", query=sql)):
            assert result["row_count"] == len(_BENCH_ROWS)
            assert result["warnings"] == ["run 'extracted' has no fact_* tables, so only its dimension and telemetry tables hold data. evaluation_process adds the metrics."]
