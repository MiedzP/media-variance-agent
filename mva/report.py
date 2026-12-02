"""Excel workbook (pivot-ready tables) and CSV extracts for Tableau."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

MONEY_COLS = {"planned_spend", "delivered_spend", "delivery_var", "invoiced_each", "invoiced_total", "invoice_var",
              "planned", "delivered", "variance"}
LINE_COLS = ["line_id", "campaign", "channel", "week", "planned_spend", "delivered_spend", "delivery_var",
             "delivery_var_pct", "invoice_count", "invoiced_each", "invoiced_total", "invoice_var", "invoice_var_pct",
             "flag_any"]


def _style(ws, df: pd.DataFrame, table_name: str | None = None):
    for c, name in enumerate(df.columns, start=1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        width = max(len(str(name)), *(len(str(v)) for v in df[name].head(200))) + 2 if len(df) else len(str(name)) + 2
        ws.column_dimensions[get_column_letter(c)].width = min(max(width, 10), 70)
        fmt = "0.0%" if str(name).endswith("_pct") else ("$#,##0.00" if name in MONEY_COLS else None)
        if fmt:
            for r in range(2, len(df) + 2):
                ws.cell(row=r, column=c).number_format = fmt
        if name == "week":
            for r in range(2, len(df) + 2):
                ws.cell(row=r, column=c).number_format = "yyyy-mm-dd"
    ws.freeze_panes = "A2"
    if table_name and len(df):
        tab = Table(displayName=table_name, ref=f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}")
        tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tab)


def _fmt_ci(t):
    v, lo, hi = t
    return f"{v:.3f} (95% CI {lo:.3f} to {hi:.3f})"


def write_workbook(path, lines, flags, queue, det, judge, time, params, llm_name):
    path = Path(path)
    lines = lines[LINE_COLS].copy()
    lines["week"] = pd.to_datetime(lines["week"])
    flags = flags.copy()
    flags["week"] = pd.to_datetime(flags["week"])

    by_channel = (lines.groupby("channel")
                  .agg(planned=("planned_spend", "sum"), delivered=("delivered_spend", "sum"), flagged_lines=("flag_any", "sum"))
                  .reset_index())
    by_channel["variance"] = by_channel["delivered"] - by_channel["planned"]
    by_channel["variance_pct"] = by_channel["variance"] / by_channel["planned"]
    by_campaign = lines.pivot_table(index="campaign", columns="channel", values="delivery_var", aggfunc="sum").reset_index()
    by_campaign.columns.name = None

    notes = pd.DataFrame({"Read me": [
        "ALL DATA IN THIS WORKBOOK IS SYNTHETIC. No real client, agency or vendor data.",
        f"Commentary drafted and judged by: {llm_name}. Every item starts as 'pending'; nothing is released until a person approves it.",
        f"Flag rules: delivered spend more than {params['delivery_tol']:.0%} above or below plan; invoice more than "
        f"{params['invoice_tol']:.0%} from delivered spend; more than one invoice per line; no invoice.",
        "Lines, Flags and Commentary are Excel Tables: select a table, then Insert > PivotTable to build your own pivots.",
        "Pivot_Channel and Pivot_Campaign_Channel are precomputed summaries (values, not native PivotTable objects).",
        "The time comparison is SIMULATED from stated assumptions; it is not a measurement of real work.",
    ]})

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        notes.to_excel(xw, sheet_name="README", index=False)
        lines.to_excel(xw, sheet_name="Lines", index=False)
        flags.to_excel(xw, sheet_name="Flags", index=False)
        queue.to_excel(xw, sheet_name="Commentary", index=False)
        by_channel.to_excel(xw, sheet_name="Pivot_Channel", index=False)
        by_campaign.to_excel(xw, sheet_name="Pivot_Campaign_Channel", index=False)

        ws = xw.sheets["README"]
        ws.column_dimensions["A"].width = 130
        ws["A1"].font = Font(bold=True)
        _style(xw.sheets["Lines"], lines, "tblLines")
        _style(xw.sheets["Flags"], flags, "tblFlags")
        _style(xw.sheets["Commentary"], queue, "tblCommentary")
        xw.sheets["Commentary"].column_dimensions["D"].width = 110
        for name, df in (("Pivot_Channel", by_channel), ("Pivot_Campaign_Channel", by_campaign)):
            _style(xw.sheets[name], df)
        ws = xw.sheets["Pivot_Channel"]
        for r in range(2, len(by_channel) + 2):
            ws.cell(row=r, column=2).number_format = "$#,##0"
            ws.cell(row=r, column=3).number_format = "$#,##0"
            ws.cell(row=r, column=5).number_format = "$#,##0"
            ws.cell(row=r, column=6).number_format = "0.0%"
        ws = xw.sheets["Pivot_Campaign_Channel"]
        for row in ws.iter_rows(min_row=2, min_col=2):
            for cell in row:
                cell.number_format = "$#,##0"

        ev = xw.book.create_sheet("Eval")
        r = 1

        def put(text, bold=False):
            nonlocal r
            ev.cell(row=r, column=1, value=text).font = Font(bold=bold)
            r += 1

        put("Error detection vs seeded errors (synthetic data)", True)
        put(f"Lines: {det['n_lines']}, seeded errors: {det['n_seeded']}, flagged: {det['n_flagged']}")
        for k in ("precision", "recall", "f1"):
            put(f"Line level {k}: {_fmt_ci(det[k])}")
        r += 1
        per = det["per_type"].copy()
        for c, name in enumerate(per.columns, start=1):
            ev.cell(row=r, column=c, value=name).font = Font(bold=True)
        for row in per.itertuples(index=False):
            r += 1
            for c, v in enumerate(row, start=1):
                ev.cell(row=r, column=c, value=(None if isinstance(v, float) and v != v else v))
        r += 2
        put("Judge agreement", True)
        put(f"Label source: {judge['label_source']} (n={judge['n']}). 'programmatic_label' means labels known by construction, not human labels.")
        put(f"Accuracy: {_fmt_ci(judge['accuracy'])}")
        put(f"Cohen's kappa: {_fmt_ci(judge['kappa'])}")
        put(f"Catch rate on unfaithful lines: {judge['catch_rate_unfaithful']:.3f}")
        put(f"False-reject rate on faithful lines: {judge['false_reject_rate_faithful']:.3f}")
        r += 1
        put("Time to reconcile (SIMULATED)", True)
        put(f"Assumed manual check: {time['assumed_manual_min_per_line']} min per line; assumed review: {time['assumed_review_min_per_flag']} min per flag")
        put(f"Measured pipeline run time: {time['measured_pipeline_seconds']:.2f} s ({llm_name})")
        put(f"Manual: {time['manual_hours']:.1f} h; assisted: {time['assisted_hours']:.1f} h; saved: {time['hours_saved']:.1f} h ({time['share_saved']:.0%})")
        ev.column_dimensions["A"].width = 60
        for col in "BCDEFGHI":
            ev.column_dimensions[col].width = 14


def write_tableau_extracts(out_dir, lines: pd.DataFrame, flags: pd.DataFrame):
    d = Path(out_dir) / "tableau"
    d.mkdir(parents=True, exist_ok=True)
    lines[LINE_COLS].to_csv(d / "lines.csv", index=False)
    flags.to_csv(d / "flags.csv", index=False)
