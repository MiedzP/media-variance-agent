"""Synthetic media plan, delivery and invoice data with seeded errors.

EVERY NUMBER HERE IS SYNTHETIC. No real client, agency or vendor data is used.
Seeded errors give us ground truth, so detection can be scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ["Paid Search", "Paid Social", "Programmatic Display", "Online Video", "Connected TV", "Retail Media"]
CAMPAIGNS = ["Spring Launch", "Back to School", "Holiday Push", "Always On", "Product Relaunch"]
ERROR_TYPES = ["overdelivery", "underdelivery", "invoice_mismatch", "duplicate_invoice", "missing_invoice"]


def generate(seed: int = 7, n_weeks: int = 12, start: str = "2026-03-02", error_rate: float = 0.12):
    """Return (plan, delivery, invoices, truth).

    plan:      one row per campaign x channel x week with planned_spend
    delivery:  platform-reported delivered_spend per line (planned x noise, plus seeded over/under delivery)
    invoices:  vendor invoices; seeded errors add a wrong amount, a duplicate, or drop the invoice
    truth:     line_id -> seeded_error ("none" or one of ERROR_TYPES)

    Noise is deliberately imperfect: some seeded errors sit close to the detection thresholds
    (so recall is below 100%), and ordinary noise occasionally crosses them (so precision is too).
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, periods=n_weeks, freq="7D")

    rows = []
    i = 0
    for campaign in CAMPAIGNS:
        for channel in CHANNELS:
            base = rng.uniform(8_000, 60_000)
            for week in weeks:
                i += 1
                rows.append(
                    {
                        "line_id": f"L{i:04d}",
                        "campaign": campaign,
                        "channel": channel,
                        "week": week.date().isoformat(),
                        "planned_spend": round(float(base * rng.uniform(0.85, 1.15)), 2),
                    }
                )
    plan = pd.DataFrame(rows)
    n = len(plan)

    seeded = np.array(["none"] * n, dtype=object)
    k = int(round(error_rate * n))
    idx = rng.choice(n, size=k, replace=False)
    kinds = rng.choice(ERROR_TYPES, size=k)
    seeded[idx] = kinds

    ratio = np.clip(rng.normal(1.0, 0.04, n), 0.88, 1.12)
    for j, kind in zip(idx, kinds):
        if kind == "overdelivery":
            ratio[j] = rng.uniform(1.08, 1.40)
        elif kind == "underdelivery":
            ratio[j] = rng.uniform(0.60, 0.92)
    delivered = np.round(plan["planned_spend"].to_numpy() * ratio, 2)
    delivery = pd.DataFrame({"line_id": plan["line_id"], "delivered_spend": delivered})

    inv_rows = []
    n_inv = 0
    for pos, (line_id, d) in enumerate(zip(plan["line_id"], delivered)):
        kind = seeded[pos]
        if kind == "missing_invoice":
            continue
        if kind == "invoice_mismatch":
            amount = round(float(d * rng.uniform(1.06, 1.25)), 2)
        else:
            amount = round(float(d * (1 + rng.normal(0, 0.004))), 2)
        for _ in range(2 if kind == "duplicate_invoice" else 1):
            n_inv += 1
            inv_rows.append({"invoice_id": f"INV{n_inv:05d}", "line_id": line_id, "invoiced_amount": amount})
    invoices = pd.DataFrame(inv_rows)

    truth = pd.DataFrame({"line_id": plan["line_id"], "seeded_error": seeded})
    return plan, delivery, invoices, truth
