"""Reconcile plan vs delivered spend vs invoices and flag lines outside tolerance."""
from __future__ import annotations

import pandas as pd

FLAG_TYPES = ["overdelivery", "underdelivery", "invoice_mismatch", "duplicate_invoice", "missing_invoice"]


def reconcile(
    plan: pd.DataFrame,
    delivery: pd.DataFrame,
    invoices: pd.DataFrame,
    delivery_tol: float = 0.10,
    invoice_tol: float = 0.03,
) -> pd.DataFrame:
    """One row per plan line with variances and boolean flag_* columns.

    delivery_tol: flag when delivered spend is more than this share above or below plan
    invoice_tol:  flag when the invoice amount differs from delivered spend by more than this share
    """
    inv = (
        invoices.groupby("line_id")
        .agg(
            invoice_count=("invoice_id", "count"),
            invoiced_each=("invoiced_amount", "mean"),
            invoiced_total=("invoiced_amount", "sum"),
        )
        .reset_index()
    )
    lines = plan.merge(delivery, on="line_id", how="left").merge(inv, on="line_id", how="left")
    lines["invoice_count"] = lines["invoice_count"].fillna(0).astype(int)

    lines["delivery_var"] = lines["delivered_spend"] - lines["planned_spend"]
    lines["delivery_var_pct"] = lines["delivery_var"] / lines["planned_spend"]
    lines["invoice_var"] = lines["invoiced_each"] - lines["delivered_spend"]
    lines["invoice_var_pct"] = lines["invoice_var"] / lines["delivered_spend"]

    lines["flag_overdelivery"] = lines["delivery_var_pct"] > delivery_tol
    lines["flag_underdelivery"] = lines["delivery_var_pct"] < -delivery_tol
    lines["flag_invoice_mismatch"] = lines["invoice_var_pct"].abs() > invoice_tol  # NaN (no invoice) -> False
    lines["flag_duplicate_invoice"] = lines["invoice_count"] > 1
    lines["flag_missing_invoice"] = lines["invoice_count"] == 0
    lines["flag_any"] = lines[[f"flag_{t}" for t in FLAG_TYPES]].any(axis=1)
    return lines


FLAG_COLUMNS = [
    "line_id", "campaign", "channel", "week", "flag_type", "planned_spend", "delivered_spend",
    "invoice_count", "invoiced_each", "delivery_var", "delivery_var_pct", "invoice_var", "invoice_var_pct",
]


def explode_flags(lines: pd.DataFrame) -> pd.DataFrame:
    """Long format: one row per (line, flag type)."""
    parts = []
    for t in FLAG_TYPES:
        sub = lines[lines[f"flag_{t}"]].copy()
        sub["flag_type"] = t
        parts.append(sub[FLAG_COLUMNS])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["line_id", "flag_type"]).reset_index(drop=True)
