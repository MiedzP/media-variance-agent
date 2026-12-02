"""Evaluation: error-detection precision/recall with bootstrap CIs, judge calibration, simulated time saved."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .reconcile import FLAG_TYPES

NAN = float("nan")


def _prf(y_true: np.ndarray, y_pred: np.ndarray):
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    p = tp / (tp + fp) if tp + fp else NAN
    r = tp / (tp + fn) if tp + fn else NAN
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else NAN
    return p, r, f


def _bootstrap(stat, n: int, n_boot: int, seed: int):
    """Percentile 95% interval from resampling rows with replacement."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return NAN, NAN
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def detection_report(lines: pd.DataFrame, truth: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Score flags against seeded errors. Line level (any flag vs any seeded error) and per error type."""
    df = lines.merge(truth, on="line_id")
    yt = (df["seeded_error"] != "none").to_numpy()
    yp = df["flag_any"].to_numpy()
    out = {"n_lines": int(len(df)), "n_seeded": int(yt.sum()), "n_flagged": int(yp.sum())}
    for i, name in enumerate(["precision", "recall", "f1"]):
        value = _prf(yt, yp)[i]
        lo, hi = _bootstrap(lambda idx, i=i: _prf(yt[idx], yp[idx])[i], len(df), n_boot, seed + i)
        out[name] = (value, lo, hi)

    rows = []
    for t in FLAG_TYPES:
        yt_t = (df["seeded_error"] == t).to_numpy()
        yp_t = df[f"flag_{t}"].to_numpy()
        p, r, _ = _prf(yt_t, yp_t)
        rlo, rhi = _bootstrap(lambda idx: _prf(yt_t[idx], yp_t[idx])[1], len(df), n_boot, seed + 10)
        plo, phi = _bootstrap(lambda idx: _prf(yt_t[idx], yp_t[idx])[0], len(df), n_boot, seed + 20)
        rows.append({
            "error_type": t, "seeded_n": int(yt_t.sum()), "flagged_n": int(yp_t.sum()),
            "recall": r, "recall_lo": rlo, "recall_hi": rhi,
            "precision": p, "precision_lo": plo, "precision_hi": phi,
        })
    out["per_type"] = pd.DataFrame(rows)
    return out


def corrupt(text: str, rng: np.random.Generator):
    """Make a commentary line unfaithful: flip a direction phrase or change one dollar amount."""
    flips = [(" over plan", " under plan"), (" under plan", " over plan"),
             (" above delivered", " below delivered"), (" below delivered", " above delivered")]
    options = [("flip", a, b) for a, b in flips if a in text]
    amounts = list(re.finditer(r"\$([\d,]+)", text))
    if amounts:
        options.append(("amount", None, None))
    kind, a, b = options[int(rng.integers(0, len(options)))]
    if kind == "flip":
        return text.replace(a, b, 1), f"direction flipped ({a.strip()} -> {b.strip()})"
    m = amounts[int(rng.integers(0, len(amounts)))]
    new = int(round(int(m.group(1).replace(",", "")) * 1.37)) + 7
    return text[: m.start()] + f"${new:,}" + text[m.end():], f"amount changed ({m.group(0)} -> ${new:,})"


def build_calibration_set(flags: pd.DataFrame, llm, n: int = 50, seed: int = 0) -> pd.DataFrame:
    """About n commentary lines, half faithful and half deliberately corrupted.

    programmatic_label is known by construction. human_label is blank: fill it by hand (faithful / unfaithful)
    to calibrate the judge against a person, then run `python -m mva calibrate`.
    """
    from .commentary import facts_from_row

    rng = np.random.default_rng(seed)
    n = min(n, len(flags))
    pick = rng.choice(len(flags), size=n, replace=False)
    bad = set(rng.permutation(n)[: n // 2].tolist())
    rows = []
    for k, pos in enumerate(pick):
        facts = facts_from_row(flags.iloc[int(pos)])
        text = llm.draft(facts)
        label, note = "faithful", ""
        if k in bad:
            text, note = corrupt(text, rng)
            label = "unfaithful"
        rows.append({
            "item_id": f"{facts['line_id']}:{facts['flag_type']}", "line_id": facts["line_id"],
            "flag_type": facts["flag_type"], "facts_json": json.dumps(facts), "commentary": text,
            "programmatic_label": label, "corruption": note, "human_label": "",
        })
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in np.unique(np.concatenate([a, b])))
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def judge_agreement(cal: pd.DataFrame, llm, label_col: str = "programmatic_label", n_boot: int = 1000, seed: int = 0) -> dict:
    """Compare the judge's verdicts with labels (faithful / unfaithful) and report agreement with bootstrap CIs."""
    d = cal.fillna("")
    d = d[d[label_col].astype(str).str.strip() != ""]
    if d.empty:
        raise ValueError(f"no labels found in column {label_col}")
    preds = []
    for _, r in d.iterrows():
        verdict = llm.judge(json.loads(r["facts_json"]), r["commentary"])["verdict"]
        preds.append("faithful" if verdict == "pass" else "unfaithful")
    y = d[label_col].astype(str).str.strip().str.lower().to_numpy()
    p = np.array(preds)

    def acc(idx):
        return float(np.mean(y[idx] == p[idx]))

    def kap(idx):
        return cohens_kappa(y[idx], p[idx])

    bad = y == "unfaithful"
    good = ~bad
    out = {
        "label_source": label_col,
        "n": int(len(d)),
        "accuracy": (acc(np.arange(len(d))),) + _bootstrap(acc, len(d), n_boot, seed),
        "kappa": (cohens_kappa(y, p),) + _bootstrap(kap, len(d), n_boot, seed + 1),
        "catch_rate_unfaithful": float(np.mean(p[bad] == "unfaithful")) if bad.any() else NAN,
        "false_reject_rate_faithful": float(np.mean(p[good] == "unfaithful")) if good.any() else NAN,
    }
    return out


def time_model(n_lines: int, n_flags: int, pipeline_seconds: float,
               manual_min_per_line: float = 1.5, review_min_per_flag: float = 1.0) -> dict:
    """SIMULATED time comparison. The per-line and per-flag minutes are assumptions, not measurements."""
    manual_hours = n_lines * manual_min_per_line / 60
    assisted_hours = (pipeline_seconds / 60 + n_flags * review_min_per_flag) / 60
    return {
        "simulated": True,
        "assumed_manual_min_per_line": manual_min_per_line,
        "assumed_review_min_per_flag": review_min_per_flag,
        "measured_pipeline_seconds": pipeline_seconds,
        "manual_hours": manual_hours,
        "assisted_hours": assisted_hours,
        "hours_saved": manual_hours - assisted_hours,
        "share_saved": 1 - assisted_hours / manual_hours if manual_hours else NAN,
    }
