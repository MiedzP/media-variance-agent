"""LLM interface for the two model steps: draft a commentary line, then judge it against the numbers.

StubLLM is deterministic and needs no network. AnthropicLLM calls the Anthropic API but has NOT been run
against the live API in development (the build environment had no network access); it is covered only by a
fake-client unit test. Run it once with your own key and review the output before trusting it.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol


class LLM(Protocol):
    def draft(self, facts: dict) -> str: ...
    def judge(self, facts: dict, text: str) -> dict: ...


def money(x: float) -> str:
    return f"${x:,.0f}"


def pct(x: float) -> str:
    return f"{abs(x) * 100:.1f}%"


class StubLLM:
    """Template drafter and rule-based judge. The judge checks every number and the direction word."""

    name = "stub"

    def draft(self, facts: dict) -> str:
        f = facts
        where = f"{f['campaign']} / {f['channel']}, week of {f['week']} (line {f['line_id']})"
        t = f["flag_type"]
        if t == "overdelivery":
            return (f"{where}: delivered spend was {money(f['delivered'])} against a plan of {money(f['planned'])}, "
                    f"{pct(f['delivery_var_pct'])} over plan ({money(f['gap_delivery'])} more than planned). "
                    "Check pacing and caps with the platform before approving the invoice.")
        if t == "underdelivery":
            return (f"{where}: delivered spend was {money(f['delivered'])} against a plan of {money(f['planned'])}, "
                    f"{pct(f['delivery_var_pct'])} under plan ({money(f['gap_delivery'])} less than planned). "
                    "Check for paused flights or lost inventory.")
        if t == "invoice_mismatch":
            direction = "above" if f["invoice_var_pct"] > 0 else "below"
            return (f"{where}: the invoice was {money(f['invoiced_each'])} against delivered spend of "
                    f"{money(f['delivered'])}, {pct(f['invoice_var_pct'])} {direction} delivered spend. "
                    "Ask the vendor to correct the invoice or explain the difference.")
        if t == "duplicate_invoice":
            return (f"{where}: {f['invoice_count']} invoices of {money(f['invoiced_each'])} each were received for "
                    f"one delivery of {money(f['delivered'])}. Hold payment on the extra invoices.")
        if t == "missing_invoice":
            return (f"{where}: no invoice was received for delivered spend of {money(f['delivered'])}. "
                    "Ask the vendor to send it before month end.")
        raise ValueError(f"unknown flag type {t}")

    def judge(self, facts: dict, text: str) -> dict:
        f = facts
        allowed_amounts = [v for v in (f.get("planned"), f.get("delivered"), f.get("invoiced_each"),
                                       f.get("gap_delivery"), f.get("gap_invoice")) if v is not None]
        allowed_pcts = [abs(v) * 100 for v in (f.get("delivery_var_pct"), f.get("invoice_var_pct")) if v is not None]

        found_amounts = [float(m.replace(",", "")) for m in re.findall(r"\$([\d,]+(?:\.\d+)?)", text)]
        found_pcts = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)%", text)]

        for a in found_amounts:
            if not any(abs(a - v) <= 1.0 for v in allowed_amounts):
                return {"verdict": "fail", "reason": f"amount ${a:,.0f} is not supported by the data"}
        for p in found_pcts:
            if not any(abs(p - v) <= 0.06 for v in allowed_pcts):
                return {"verdict": "fail", "reason": f"percentage {p}% is not supported by the data"}

        t = f["flag_type"]
        required = {
            "overdelivery": [f.get("planned"), f.get("delivered")],
            "underdelivery": [f.get("planned"), f.get("delivered")],
            "invoice_mismatch": [f.get("invoiced_each"), f.get("delivered")],
            "duplicate_invoice": [f.get("invoiced_each"), f.get("delivered")],
            "missing_invoice": [f.get("delivered")],
        }[t]
        for v in required:
            if v is not None and not any(abs(a - v) <= 1.0 for a in found_amounts):
                return {"verdict": "fail", "reason": f"required amount {money(v)} is missing"}
        if f["line_id"] not in text:
            return {"verdict": "fail", "reason": "line id is missing"}

        if t == "overdelivery" and ("over plan" not in text or "under plan" in text):
            return {"verdict": "fail", "reason": "direction should be over plan"}
        if t == "underdelivery" and ("under plan" not in text or "over plan" in text):
            return {"verdict": "fail", "reason": "direction should be under plan"}
        if t == "invoice_mismatch":
            want, other = ("above delivered", "below delivered") if f["invoice_var_pct"] > 0 else ("below delivered", "above delivered")
            if want not in text or other in text:
                return {"verdict": "fail", "reason": f"direction should be {want}"}
        if t == "duplicate_invoice" and f"{f['invoice_count']} invoices" not in text:
            return {"verdict": "fail", "reason": "invoice count is missing or wrong"}
        if t == "missing_invoice" and "no invoice" not in text:
            return {"verdict": "fail", "reason": "should say no invoice was received"}
        return {"verdict": "pass", "reason": "numbers and direction match the data"}


DRAFT_SYSTEM = (
    "You write one short variance note for a media finance analyst. Use plain language, two sentences at most. "
    "Use only the numbers in the JSON facts and do not invent causes. State the line id, the amounts, the "
    "percentage and whether spend is over plan, under plan, above delivered spend or below delivered spend. "
    "End with one suggested check."
)
JUDGE_SYSTEM = (
    "You check a variance note against the JSON facts. Fail the note if any number, percentage, direction "
    "(over/under plan, above/below delivered spend) or invoice count does not match the facts, or if it states a "
    "cause the facts do not support. Reply with JSON only: {\"verdict\": \"pass\" or \"fail\", \"reason\": \"...\"}."
)


class AnthropicLLM:
    """Anthropic API drafter and judge. Fails closed: unparseable judge output counts as a fail."""

    name = "anthropic"

    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic  # imported lazily so the stub path needs no extra install

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("MVA_MODEL", "claude-sonnet-5-5")

    def _ask(self, system: str, user: str, max_tokens: int = 400) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text.strip()

    def draft(self, facts: dict) -> str:
        return self._ask(DRAFT_SYSTEM, json.dumps(facts))

    def judge(self, facts: dict, text: str) -> dict:
        raw = self._ask(JUDGE_SYSTEM, json.dumps({"facts": facts, "commentary": text}))
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            verdict = str(data.get("verdict", "")).lower()
            if verdict not in ("pass", "fail"):
                raise ValueError("bad verdict")
            return {"verdict": verdict, "reason": str(data.get("reason", ""))}
        except (ValueError, json.JSONDecodeError):
            return {"verdict": "fail", "reason": "unparseable judge output"}
