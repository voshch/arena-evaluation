"""LaTeX and tabular exports (CSV, Parquet, standalone booktabs LaTeX) for reports and queries."""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal

import polars as pl

from arena_evaluation.presentation.plot_types.table import TableRenderer

if TYPE_CHECKING:
    from .report_builder import ReportBuilder

TableExportFormat = Literal["csv", "parquet", "latex"]
TABLE_EXPORT_FORMATS: Final[frozenset[str]] = frozenset({"csv", "parquet", "latex"})
MAX_LATEX_TABLE_ROWS: Final[int] = 10_000
_FORMAT_EXTENSIONS: Final[dict[str, str]] = {
    "csv": ".csv",
    "parquet": ".parquet",
    "latex": ".tex",
}

__all__ = [
    "MAX_LATEX_TABLE_ROWS",
    "TABLE_EXPORT_FORMATS",
    "LatexExport",
    "ReportTableExports",
    "TableExport",
    "TableExportFormat",
    "export_frame",
    "export_report_latex",
    "export_report_tables",
    "latex_escape",
    "table_to_booktabs",
]

_TEXT_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LatexExport:
    """The written LaTeX file and the report blocks that made it."""

    path: pathlib.Path
    tables: tuple[str, ...]
    figures: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TableExport:
    """One written tabular export artifact (CSV, Parquet, or standalone LaTeX table)."""

    path: pathlib.Path
    format: TableExportFormat
    row_count: int
    columns: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ReportTableExports:
    """Per-table export artifacts written from a built ReportBuilder."""

    output_dir: pathlib.Path
    tables: tuple[str, ...]
    paths_by_format: dict[str, tuple[pathlib.Path, ...]]


def latex_escape(value: str) -> str:
    """Escape the characters LaTeX treats specially, so a report value compiles."""
    flattened = str(value).replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    return "".join(_TEXT_ESCAPES.get(character, character) for character in flattened)


def table_to_booktabs(headers: list[str], rows: list[list[str]], *, caption: str | None = None) -> str:
    """A booktabs tabular with every header and cell escaped."""
    escaped_headers = [latex_escape(header) for header in headers]
    body = "\n".join(" & ".join(latex_escape(cell) for cell in row) + r" \\" for row in rows)
    caption_line = f"\\caption{{{latex_escape(caption)}}}\n" if caption else ""
    return f"\\begin{{table}}[htbp]\n\\centering\n{caption_line}\\begin{{tabular}}{{{'l' * len(escaped_headers)}}}\n\\toprule\n{' & '.join(escaped_headers)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}"


_FORMAT_MAP: Final[dict[str, TableExportFormat]] = {
    "csv": "csv",
    "parquet": "parquet",
    "latex": "latex",
}


def _checked_table_formats(formats: Sequence[str]) -> tuple[TableExportFormat, ...]:
    """Validate and deduplicate requested table export formats in request order."""
    if not formats:
        raise ValueError(f"at least one export format is required; supported: {sorted(TABLE_EXPORT_FORMATS)}")
    unknown = set(formats) - TABLE_EXPORT_FORMATS
    if unknown:
        raise ValueError(f"unknown table export format(s) {sorted(unknown)}; supported: {sorted(TABLE_EXPORT_FORMATS)}")
    return tuple(dict.fromkeys(_FORMAT_MAP[fmt] for fmt in formats))


def _latex_column_expr(col: str, dtype: pl.DataType, schema_names: frozenset[str]) -> pl.Expr:
    """Format and LaTeX-escape one column as a vectorized Polars string expression."""
    reason_col = f"{col}_null_reason"
    null_fallback = pl.coalesce(pl.col(reason_col).cast(pl.String), pl.lit("NULL")) if reason_col in schema_names else pl.lit("NULL")
    if dtype.is_float():
        raw = pl.when(pl.col(col).is_null() | pl.col(col).is_nan()).then(null_fallback).otherwise(pl.col(col).round(3).cast(pl.String))
    else:
        raw = pl.when(pl.col(col).is_null()).then(null_fallback).otherwise(pl.col(col).cast(pl.String))
    return raw.str.replace_many(["\r\n", "\n", "\t"], [" ", " ", " "]).str.replace_many(list(_TEXT_ESCAPES.keys()), list(_TEXT_ESCAPES.values()))


def _frame_to_latex_booktabs(df: pl.DataFrame, *, caption: str | None = None) -> str:
    """Render a Polars DataFrame to a standalone booktabs LaTeX table using vectorized Polars expressions."""
    schema_names = frozenset(df.schema.names())
    cols = [col for col in df.columns if not (col.endswith("_null_reason") and col.removesuffix("_null_reason") in schema_names)]
    if not cols:
        cols = list(df.columns)
    escaped_headers = [latex_escape(header) for header in cols]
    if df.height > 0:
        row_expr = pl.concat_str(
            [_latex_column_expr(col, df.schema[col], schema_names) for col in cols],
            separator=" & ",
        ) + pl.lit(r" \\")
        body = "\n".join(df.select(row_expr.alias("_row")).get_column("_row"))
    else:
        body = ""
    caption_line = f"\\caption{{{latex_escape(caption)}}}\n" if caption else ""
    return f"\\begin{{table}}[htbp]\n\\centering\n{caption_line}\\begin{{tabular}}{{{'l' * len(escaped_headers)}}}\n\\toprule\n{' & '.join(escaped_headers)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}"


def export_frame(
    df: pl.DataFrame,
    output_path: pathlib.Path,
    fmt: str,
    *,
    caption: str | None = None,
    headers: list[str] | None = None,
    rows: list[list[str]] | None = None,
) -> TableExport:
    """Write one Polars DataFrame to CSV, Parquet, or a standalone booktabs LaTeX table snippet."""
    validated = _checked_table_formats((fmt,))[0]
    if df.width == 0:
        raise ValueError("Cannot export a DataFrame with zero columns.")
    nested = [name for name, dtype in df.schema.items() if dtype.is_nested()]
    if nested and validated != "parquet":
        raise ValueError(f"{validated} export cannot hold the nested column(s) {nested}; export to parquet, or unnest them in the query.")
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if validated == "csv":
        df.write_csv(target)
    elif validated == "parquet":
        df.write_parquet(target)
    else:
        if headers is not None and rows is not None:
            tex = table_to_booktabs(headers, rows, caption=caption)
        else:
            if df.height > MAX_LATEX_TABLE_ROWS:
                raise ValueError(f"LaTeX export refuses {df.height} rows (limit {MAX_LATEX_TABLE_ROWS}); export to parquet or csv, or aggregate/filter the query first.")
            tex = _frame_to_latex_booktabs(df, caption=caption)
        target.write_text(tex + "\n", encoding="utf-8")

    return TableExport(
        path=target,
        format=validated,
        row_count=df.height,
        columns=tuple(df.columns),
    )


def export_report_tables(
    builder: ReportBuilder,
    output_dir: pathlib.Path,
    formats: Sequence[str] = ("parquet",),
) -> ReportTableExports:
    """Export every approved ``type: table`` block of a built report into individual files per format."""
    build = builder.build_result
    if build is None:
        raise RuntimeError("The report must be built before its tables can be exported; call build() or build_tables() first.")
    validated_formats = _checked_table_formats(formats)
    dest = pathlib.Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    specs = {spec.id: spec for spec in builder.manifest.plots}
    exported_ids: list[str] = []
    by_format: dict[str, list[pathlib.Path]] = {fmt: [] for fmt in validated_formats}

    for record in build.plots:
        spec = specs.get(record.plot_id)
        if not record.passed or spec is None:
            continue
        resolved = builder.resolved_spec(spec)
        if resolved.type != "table":
            continue
        frame, diagnostics = builder.resolve_plot(spec)
        if diagnostics.status == "FAILED":
            continue
        headers: list[str] | None = None
        rows: list[list[str]] | None = None
        if "latex" in validated_formats:
            headers, rows = TableRenderer(resolved).tableau(frame)
        for fmt in validated_formats:
            target = dest / f"{record.plot_id}{_FORMAT_EXTENSIONS[fmt]}"
            export_frame(
                frame,
                target,
                fmt,
                caption=resolved.title or resolved.id,
                headers=headers if fmt == "latex" else None,
                rows=rows if fmt == "latex" else None,
            )
            by_format[fmt].append(target)
        exported_ids.append(record.plot_id)

    if not exported_ids:
        raise RuntimeError("No approved table blocks were resolved, so no table exports were written.")
    return ReportTableExports(
        output_dir=dest,
        tables=tuple(exported_ids),
        paths_by_format={fmt: tuple(paths) for fmt, paths in by_format.items()},
    )


def _figure_block(caption: str, relative_path: str) -> str:
    return f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{{\\detokenize{{{relative_path}}}}}\n\\caption{{{latex_escape(caption)}}}\n\\end{{figure}}"


def export_report_latex(builder: ReportBuilder, output_path: pathlib.Path) -> LatexExport:
    """Write one LaTeX document with the report's approved tables and rendered figures."""
    build = builder.build_result
    if build is None:
        raise RuntimeError("The report must be built before it can be exported; call build() first.")
    output = pathlib.Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = builder.manifest
    specs = {spec.id: spec for spec in manifest.plots}
    table_ids: list[str] = []
    figure_ids: list[str] = []
    blocks: list[str] = [r"\section*{" + latex_escape(manifest.title or builder.report_name) + "}"]

    for record in build.plots:
        spec = specs.get(record.plot_id)
        if not record.passed or spec is None:
            continue
        resolved = builder.resolved_spec(spec)
        if resolved.type == "table":
            frame, diagnostics = builder.resolve_plot(spec)
            if diagnostics.status == "FAILED":
                continue
            headers, rows = TableRenderer(resolved).tableau(frame)
            blocks.append(table_to_booktabs(headers, rows, caption=resolved.title or resolved.id))
            table_ids.append(record.plot_id)
        else:
            png = builder.plots_dir / f"{record.plot_id}.png"
            if not png.is_file():
                continue
            relative = pathlib.Path(os.path.relpath(png, output.parent)).as_posix()
            blocks.append(_figure_block(resolved.title or resolved.id, relative))
            figure_ids.append(record.plot_id)

    if not figure_ids and not table_ids:
        raise RuntimeError("Nothing approved was rendered, so there is no LaTeX report to export.")
    document = "\\documentclass[10pt]{article}\n\\usepackage[margin=2cm]{geometry}\n\\usepackage{booktabs}\n\\usepackage{graphicx}\n\\usepackage[T1]{fontenc}\n\\begin{document}\n" + "\n\n".join(blocks) + "\n\\end{document}\n"
    output.write_text(document, encoding="utf-8")
    return LatexExport(path=output, tables=tuple(table_ids), figures=tuple(figure_ids))
