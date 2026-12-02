"""End-to-end run: synthesize -> reconcile -> draft and judge -> evaluate -> workbook. Nothing is released."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import evaluate, report, synth
from .commentary import build_queue
from .llm import StubLLM
from .reconcile import explode_flags, reconcile


def run(out_dir="out", seed: int = 7, llm=None, delivery_tol: float = 0.10, invoice_tol: float = 0.03,
        n_calibration: int = 50) -> dict:
    llm = llm or StubLLM()
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "outbox").mkdir(parents=True, exist_ok=True)

    plan, delivery, invoices, truth = synth.generate(seed)
    plan.to_csv(out / "data" / "plan.csv", index=False)
    delivery.to_csv(out / "data" / "delivery.csv", index=False)
    invoices.to_csv(out / "data" / "invoices.csv", index=False)
    truth.to_csv(out / "data" / "seeded_errors_ground_truth.csv", index=False)

    t0 = time.perf_counter()
    lines = reconcile(plan, delivery, invoices, delivery_tol, invoice_tol)
    flags = explode_flags(lines)
    queue = build_queue(flags, llm)
    pipeline_seconds = time.perf_counter() - t0

    det = evaluate.detection_report(lines, truth, seed=seed)
    cal = evaluate.build_calibration_set(flags, llm, n=n_calibration, seed=seed)
    judge = evaluate.judge_agreement(cal, llm, seed=seed)
    tm = evaluate.time_model(len(lines), len(flags), pipeline_seconds)

    queue.to_csv(out / "commentary_queue.csv", index=False)
    cal.to_csv(out / "calibration_set.csv", index=False)
    params = {"delivery_tol": delivery_tol, "invoice_tol": invoice_tol}
    report.write_workbook(out / "variance_report.xlsx", lines, flags, queue, det, judge, tm, params, llm.name)
    report.write_tableau_extracts(out, lines, flags)

    metrics = {
        "llm": llm.name, "seed": seed, "params": params,
        "detection": {k: det[k] for k in ("n_lines", "n_seeded", "n_flagged", "precision", "recall", "f1")},
        "per_type": det["per_type"].round(3).to_dict(orient="records"),
        "judge": judge, "time_simulated": tm,
        "queue": {"items": int(len(queue)), "pending": int((queue["status"] == "pending").sum()),
                  "judge_pass": int((queue["judge_verdict"] == "pass").sum())},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics
