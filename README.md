# media-variance-agent

Reconciles a media plan to delivered spend and vendor invoices, flags lines outside tolerance, drafts a plain-language
note for each flag, has a second step check each note against the numbers, and holds everything until a person
approves it.

**All data is synthetic.** No real client, agency or vendor data is used anywhere. Seeded errors give ground truth so the
detection can be scored. Results below describe this synthetic setup, not real media operations.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                       # 12 tests
python -m mva run --out out               # synthetic data -> reconcile -> draft + judge -> evaluate -> workbook
python -m mva approve --out out --all-passed   # the only step that releases anything (writes out/outbox/)
python scripts/seed_sweep.py              # stability of precision/recall across 30 synthetic seeds
```

`python -m mva run --llm anthropic` swaps the stub for the Anthropic API (needs `pip install anthropic` and
`ANTHROPIC_API_KEY`; model defaults to `claude-sonnet-5-5`, override with `MVA_MODEL`).

## What it does

1. `synth.py` builds 360 plan lines (5 campaigns x 6 channels x 12 weeks), delivered spend and invoices. About 12% of lines
   get one seeded error: over-delivery, under-delivery, invoice amount mismatch, duplicate invoice or missing invoice.
2. `reconcile.py` flags delivered spend more than 10% off plan, invoices more than 3% off delivered spend, more than one
   invoice per line, or no invoice.
3. `llm.py` drafts one note per flag and judges it. The judge fails a note if any amount, percentage, direction
   (over/under plan, above/below delivered) or invoice count does not match the facts. It fails closed.
4. `commentary.py` queues every note as `pending`. Judge-failed notes cannot be approved without an explicit override.
   `release` writes approved notes to `out/outbox/`. It contacts no external system.
5. `evaluate.py` scores detection against the seeded errors with bootstrap 95% intervals, checks judge agreement, and runs a
   simulated time comparison.
6. `report.py` writes `variance_report.xlsx` plus CSV extracts in `out/tableau/`.

## Results on the synthetic data (seed 7, stub LLM)

| Measure | Result |
|---|---|
| Lines / seeded errors / flagged | 360 / 43 / 47 |
| Line-level precision | 0.915 (95% bootstrap CI 0.833 to 0.981) |
| Line-level recall | 1.000 (CI 1.000 to 1.000) |
| Precision across 30 seeds | mean 0.918, range 0.857 to 0.977 |
| Recall across 30 seeds | mean 0.973, range 0.930 to 1.000 |
| Weakest type | under-delivery precision 0.571 (4 seeded, 7 flagged, CI 0.143 to 1.000) |
| Simulated time to reconcile | 9.0 h manual vs 0.8 h assisted (assumptions below) |

Read these carefully:

- **Recall of 1.000 is a seed-7 result.** No seeded error landed near a threshold. Across 30 seeds recall averages 0.973
  and the bootstrap interval collapses to a point when nothing is missed, so use the sweep, not the single interval.
- **False flags come from ordinary noise** crossing the 10% tolerance, mostly on under-delivery. That is a tolerance
  setting, not a model failure.
- **The judge numbers are not evidence about an LLM.** The stub judge is rule-based, so 47 of 47 agreement tests the
  plumbing only. The 47 calibration lines are the full flag set (fewer than 50). Their labels are *programmatic*
  (half the notes were deliberately corrupted), not human.
- **Time saved is SIMULATED.** It assumes 1.5 minutes to check a line by hand and 1.0 minute to review a flag. Change the
  assumptions in `evaluate.time_model`; replace them with a real time study before quoting a number.

## What this is not

- Not tested against the live Anthropic API. `AnthropicLLM` is covered only by a fake-client unit test.
- Not human-calibrated yet. `out/calibration_set.csv` has a blank `human_label` column. Fill it with `faithful` or
  `unfaithful` for about 50 lines, then run `python -m mva calibrate --llm anthropic` to get accuracy and Cohen's kappa
  with bootstrap CIs against a person.
- The Excel workbook has **Excel Tables** (`tblLines`, `tblFlags`, `tblCommentary`) ready for Insert > PivotTable, plus two
  precomputed summary sheets. It contains no native PivotTable objects.
- No Tableau workbook is included. `out/tableau/lines.csv` and `flags.csv` are the extracts to connect to.
- Not production software: no authentication, no real data connectors, no audit log beyond the queue file.

## Layout

```
mva/synth.py       synthetic plan, delivery, invoices, ground truth
mva/reconcile.py   variances and flags
mva/llm.py         LLM interface, StubLLM, AnthropicLLM
mva/commentary.py  draft + judge queue, approval, release
mva/evaluate.py    detection metrics, judge calibration, bootstrap, time model
mva/report.py      Excel workbook and Tableau CSV extracts
mva/pipeline.py    end-to-end run; mva/__main__.py is the CLI
ADOPTION_NOTE.md   one-page pilot plan
```
