"""Command line: python -m mva run | approve | calibrate"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import commentary, evaluate
from .llm import AnthropicLLM, StubLLM
from .pipeline import run


def _llm(name: str):
    return AnthropicLLM() if name == "anthropic" else StubLLM()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mva")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="generate synthetic data, reconcile, draft + judge commentary, evaluate, write workbook")
    p.add_argument("--out", default="out")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--llm", choices=["stub", "anthropic"], default="stub")

    p = sub.add_parser("approve", help="approve queued commentary and release it to out/outbox")
    p.add_argument("--out", default="out")
    p.add_argument("--all-passed", action="store_true", help="approve every pending item the judge passed")
    p.add_argument("--ids", nargs="*", default=[], help="approve specific item ids (e.g. L0001:overdelivery)")
    p.add_argument("--allow-failed", action="store_true", help="human override for items the judge failed")

    p = sub.add_parser("calibrate", help="score the judge against your hand labels in calibration_set.csv")
    p.add_argument("--out", default="out")
    p.add_argument("--llm", choices=["stub", "anthropic"], default="stub")

    a = ap.parse_args(argv)
    out = Path(a.out)

    if a.cmd == "run":
        m = run(out, seed=a.seed, llm=_llm(a.llm))
        print(json.dumps({k: m[k] for k in ("llm", "detection", "queue")}, indent=2, default=float))
        print(f"Workbook: {out / 'variance_report.xlsx'}  (nothing released; queue is pending)")
    elif a.cmd == "approve":
        q = pd.read_csv(out / "commentary_queue.csv").fillna("")
        q = commentary.approve(q, ids=a.ids, all_passed=a.all_passed, allow_failed=a.allow_failed)
        q = commentary.release(q, out / "outbox" / "approved_commentary.csv")
        q.to_csv(out / "commentary_queue.csv", index=False)
        print(q["status"].value_counts().to_string())
    elif a.cmd == "calibrate":
        cal = pd.read_csv(out / "calibration_set.csv").fillna("")
        col = "human_label" if (cal["human_label"].astype(str).str.strip() != "").any() else "programmatic_label"
        print(json.dumps(evaluate.judge_agreement(cal, _llm(a.llm), label_col=col), indent=2, default=float))


if __name__ == "__main__":
    main()
