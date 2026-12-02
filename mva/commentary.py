"""Draft, judge, queue and approve commentary. Nothing is released until a person approves it."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _num(x):
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    return float(x)


def facts_from_row(r) -> dict:
    inv_var = _num(r["invoice_var"])
    return {
        "line_id": str(r["line_id"]),
        "campaign": str(r["campaign"]),
        "channel": str(r["channel"]),
        "week": str(r["week"])[:10],
        "flag_type": str(r["flag_type"]),
        "planned": _num(r["planned_spend"]),
        "delivered": _num(r["delivered_spend"]),
        "invoiced_each": _num(r["invoiced_each"]),
        "invoice_count": int(r["invoice_count"]),
        "delivery_var_pct": _num(r["delivery_var_pct"]),
        "invoice_var_pct": _num(r["invoice_var_pct"]),
        "gap_delivery": abs(_num(r["delivery_var"])),
        "gap_invoice": abs(inv_var) if inv_var is not None else None,
    }


QUEUE_COLUMNS = ["item_id", "line_id", "flag_type", "commentary", "judge_verdict", "judge_reason", "status", "approved_at"]


def build_queue(flags: pd.DataFrame, llm) -> pd.DataFrame:
    """Draft and judge one commentary line per flag. Every row starts as 'pending'."""
    rows = []
    for _, r in flags.iterrows():
        facts = facts_from_row(r)
        text = llm.draft(facts)
        verdict = llm.judge(facts, text)
        rows.append({
            "item_id": f"{facts['line_id']}:{facts['flag_type']}",
            "line_id": facts["line_id"],
            "flag_type": facts["flag_type"],
            "commentary": text,
            "judge_verdict": verdict["verdict"],
            "judge_reason": verdict["reason"],
            "status": "pending",
            "approved_at": "",
        })
    return pd.DataFrame(rows, columns=QUEUE_COLUMNS)


def approve(queue: pd.DataFrame, ids=None, all_passed: bool = False, allow_failed: bool = False, now=None) -> pd.DataFrame:
    """Mark items approved. Items the judge failed need allow_failed=True (an explicit human override)."""
    q = queue.copy()
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    if all_passed:
        target = q.index[(q["status"] == "pending") & (q["judge_verdict"] == "pass")]
    else:
        ids = list(ids or [])
        unknown = [i for i in ids if i not in set(q["item_id"])]
        if unknown:
            raise ValueError(f"unknown item ids: {unknown}")
        target = q.index[q["item_id"].isin(ids) & (q["status"] == "pending")]
        failed = q.loc[target][q.loc[target, "judge_verdict"] != "pass"]["item_id"].tolist()
        if failed and not allow_failed:
            raise ValueError(f"judge failed these items; pass allow_failed to override: {failed}")
    q.loc[target, "status"] = "approved"
    q.loc[target, "approved_at"] = stamp
    return q


def release(queue: pd.DataFrame, outbox_path) -> pd.DataFrame:
    """The only 'send' step: write approved items to the outbox file and mark them released.

    This writes a local CSV. It does not contact any external system.
    """
    q = queue.copy()
    approved = q[q["status"] == "approved"]
    if len(approved):
        path = Path(outbox_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        to_write = approved
        if path.exists():
            to_write = pd.concat([pd.read_csv(path).fillna(""), approved], ignore_index=True)
        to_write.to_csv(path, index=False)
        q.loc[approved.index, "status"] = "released"
    return q
