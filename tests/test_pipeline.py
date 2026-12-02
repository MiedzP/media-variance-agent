import json
import types

import numpy as np
import pandas as pd
import pytest

from mva import commentary, evaluate, synth
from mva.commentary import build_queue, facts_from_row
from mva.llm import AnthropicLLM, StubLLM
from mva.pipeline import run
from mva.reconcile import explode_flags, reconcile


def small_frames():
    plan = pd.DataFrame({
        "line_id": ["A", "B", "C", "D", "E", "F"], "campaign": ["c"] * 6, "channel": ["ch"] * 6,
        "week": ["2026-03-02"] * 6, "planned_spend": [1000.0] * 6,
    })
    delivery = pd.DataFrame({"line_id": list("ABCDEF"), "delivered_spend": [1000.0, 1300.0, 700.0, 1000.0, 1000.0, 1000.0]})
    invoices = pd.DataFrame({
        "invoice_id": ["1", "2", "3", "4", "5", "6"], "line_id": ["A", "B", "C", "D", "E", "E"],
        "invoiced_amount": [1000.0, 1300.0, 700.0, 1100.0, 1000.0, 1000.0],
    })  # F has no invoice, D is 10% above delivered, E is duplicated
    return plan, delivery, invoices


def test_synth_is_deterministic_and_has_ground_truth():
    a = synth.generate(seed=3)
    b = synth.generate(seed=3)
    assert a[0].equals(b[0]) and a[2].equals(b[2])
    truth = a[3]
    assert len(truth) == 360
    assert 0.10 <= (truth["seeded_error"] != "none").mean() <= 0.14
    inv = a[2]
    dup = truth.loc[truth.seeded_error == "duplicate_invoice", "line_id"]
    miss = truth.loc[truth.seeded_error == "missing_invoice", "line_id"]
    assert (inv.groupby("line_id").size().reindex(dup) == 2).all()
    assert not inv["line_id"].isin(miss).any()


def test_reconcile_flags_each_error_type():
    lines = reconcile(*small_frames()).set_index("line_id")
    assert not lines.loc["A", "flag_any"]
    assert lines.loc["B", "flag_overdelivery"]
    assert lines.loc["C", "flag_underdelivery"]
    assert lines.loc["D", "flag_invoice_mismatch"]
    assert lines.loc["E", "flag_duplicate_invoice"]
    assert lines.loc["F", "flag_missing_invoice"] and not lines.loc["F", "flag_invoice_mismatch"]


def _queue():
    flags = explode_flags(reconcile(*small_frames()))
    return flags, build_queue(flags, StubLLM())


def test_judge_passes_faithful_and_fails_corrupted():
    flags, queue = _queue()
    assert (queue["judge_verdict"] == "pass").all()
    llm = StubLLM()
    rng = np.random.default_rng(0)
    for _, r in flags.iterrows():
        facts = facts_from_row(r)
        text = llm.draft(facts)
        for _ in range(5):
            bad, _note = evaluate.corrupt(text, rng)
            assert bad != text
            assert llm.judge(facts, bad)["verdict"] == "fail"


def test_judge_catches_wrong_direction_and_wrong_count():
    flags, _ = _queue()
    llm = StubLLM()
    over = facts_from_row(flags[flags.flag_type == "overdelivery"].iloc[0])
    assert llm.judge(over, llm.draft(over).replace(" over plan", " under plan"))["verdict"] == "fail"
    dup = facts_from_row(flags[flags.flag_type == "duplicate_invoice"].iloc[0])
    assert llm.judge(dup, llm.draft(dup).replace("2 invoices", "3 invoices"))["verdict"] == "fail"


def test_nothing_is_released_until_approved(tmp_path):
    run(tmp_path, seed=7)
    assert list((tmp_path / "outbox").iterdir()) == []
    q = pd.read_csv(tmp_path / "commentary_queue.csv")
    assert (q["status"] == "pending").all()

    approved = commentary.approve(q.fillna(""), all_passed=True)
    released = commentary.release(approved, tmp_path / "outbox" / "approved_commentary.csv")
    out = pd.read_csv(tmp_path / "outbox" / "approved_commentary.csv")
    assert len(out) == (q["judge_verdict"] == "pass").sum()
    assert (released["status"] == "released").sum() == len(out)


def test_judge_failed_items_need_explicit_override():
    q = pd.DataFrame([{"item_id": "X:overdelivery", "line_id": "X", "flag_type": "overdelivery", "commentary": "t",
                       "judge_verdict": "fail", "judge_reason": "r", "status": "pending", "approved_at": ""}])
    assert (commentary.approve(q, all_passed=True)["status"] == "pending").all()
    with pytest.raises(ValueError):
        commentary.approve(q, ids=["X:overdelivery"])
    assert commentary.approve(q, ids=["X:overdelivery"], allow_failed=True)["status"].iloc[0] == "approved"
    with pytest.raises(ValueError):
        commentary.approve(q, ids=["nope"])


def test_release_appends_instead_of_overwriting(tmp_path):
    def row(i):
        return {"item_id": i, "line_id": i, "flag_type": "overdelivery", "commentary": "t", "judge_verdict": "pass",
                "judge_reason": "", "status": "approved", "approved_at": "x"}
    path = tmp_path / "o.csv"
    commentary.release(pd.DataFrame([row("A")]), path)
    commentary.release(pd.DataFrame([row("B")]), path)
    assert list(pd.read_csv(path)["item_id"]) == ["A", "B"]


def test_detection_metrics_are_sane_and_ci_brackets_estimate():
    plan, delivery, invoices, truth = synth.generate(seed=7)
    det = evaluate.detection_report(reconcile(plan, delivery, invoices), truth, n_boot=300)
    for k in ("precision", "recall", "f1"):
        v, lo, hi = det[k]
        assert 0 <= lo <= v <= hi <= 1
    assert len(det["per_type"]) == 5
    # seeded errors can sit near the thresholds, so across seeds recall is not always perfect
    recalls = []
    for s in range(1, 21):
        p, d, i, t = synth.generate(seed=s)
        recalls.append(evaluate.detection_report(reconcile(p, d, i), t, n_boot=20)["recall"][0])
    assert min(recalls) < 1.0


def test_kappa_and_judge_agreement():
    a = np.array(["faithful", "unfaithful", "faithful", "unfaithful"])
    assert evaluate.cohens_kappa(a, a) == 1.0
    assert evaluate.cohens_kappa(a, a[::-1]) < 1.0
    flags, _ = _queue()
    cal = evaluate.build_calibration_set(flags, StubLLM(), n=len(flags), seed=1)
    assert (cal["programmatic_label"] == "unfaithful").sum() == len(flags) // 2 and (cal["human_label"] == "").all()
    res = evaluate.judge_agreement(cal, StubLLM(), n_boot=100)
    assert res["accuracy"][0] == 1.0  # the stub is rule-based, so this checks plumbing only


def test_time_model_is_marked_simulated():
    tm = evaluate.time_model(360, 50, 2.0)
    assert tm["simulated"] and tm["manual_hours"] == 9.0 and tm["hours_saved"] > 0


def test_anthropic_llm_parsing_with_fake_client():
    class Fake:
        def __init__(self, text):
            self.messages = types.SimpleNamespace(create=lambda **kw: types.SimpleNamespace(content=[types.SimpleNamespace(text=text)]))

    facts = {"line_id": "L1"}
    assert AnthropicLLM(client=Fake('Here: {"verdict": "pass", "reason": "ok"}'), model="m").judge(facts, "t")["verdict"] == "pass"
    assert AnthropicLLM(client=Fake("not json"), model="m").judge(facts, "t")["verdict"] == "fail"  # fails closed
    assert AnthropicLLM(client=Fake('{"verdict": "maybe"}'), model="m").judge(facts, "t")["verdict"] == "fail"
    assert AnthropicLLM(client=Fake("A note."), model="m").draft(facts) == "A note."


def test_workbook_has_tables_and_expected_sheets(tmp_path):
    from openpyxl import load_workbook
    run(tmp_path, seed=7)
    wb = load_workbook(tmp_path / "variance_report.xlsx")
    assert set(wb.sheetnames) >= {"README", "Lines", "Flags", "Commentary", "Pivot_Channel", "Pivot_Campaign_Channel", "Eval"}
    assert "tblLines" in wb["Lines"].tables and "tblFlags" in wb["Flags"].tables
    assert (tmp_path / "tableau" / "lines.csv").exists()
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["time_simulated"]["simulated"] is True
