# Pilot plan: media-variance agent for one finance team

**Goal.** Show in four weeks, with one team, that the agent cuts reconciliation time without letting more errors through.
This is a plan, not a result. No pilot has been run, and the repo uses synthetic data only.

**Team and scope.** One client-finance team reconciling one month of plan vs delivered spend vs invoices for a small set of
accounts (about 300 to 500 lines). Start with the five flag types in this repo. Read-only access to exports; the agent
never posts to a finance system.

## Phases

| Week | What happens |
|---|---|
| 1 | Baseline. The team reconciles as usual and logs minutes per cycle and every error found. |
| 2 | Shadow mode. The agent runs on the same data. Analysts compare its flags with their own findings. Nothing is used yet. |
| 3 | Assisted mode. Analysts start from the agent's flags and notes, approve or edit each note, and log minutes again. |
| 4 | Review. Compare weeks 1 and 3, tune thresholds, decide whether to scale. |

## Metrics

| Metric | How it is measured | Why it matters |
|---|---|---|
| Hours per reconciliation cycle | Analyst time log, week 1 vs week 3 | The savings claim |
| Error rate | Errors found after approval per 1,000 lines (escaped errors), plus errors the baseline found that the agent missed | Safety: faster must not mean sloppier |
| False-flag rate | Share of flags analysts dismiss | Noise that eats the time saved |
| Judge failure rate | Share of drafted notes the judge fails | Tells us if the drafter is reliable |
| Edit rate | Share of approved notes analysts rewrite | Whether the notes are usable |

Targets are set with the team in week 1, after the baseline. Hours saved and error rate are the two numbers that decide.

## Guardrails

- Every note starts pending; a person approves before anything is released. Judge-failed notes need an explicit override.
- Thresholds (10% delivery, 3% invoice) are set per account, and the team can change them.
- Analysts keep the right to ignore any flag. Dismissals are logged, not penalised.
- Data stays inside the team's approved environment. Use a model and hosting setup the company has already approved.

## Scale decision (end of week 4)

Scale to a second team only if hours per cycle fall meaningfully, escaped errors do not rise, and analysts would keep using
it. Otherwise fix the named cause first: thresholds, note quality or data quality.

## Adoption risks

- Analysts distrust flags they cannot trace: every note shows the line id and the numbers behind it.
- Alert fatigue: tune tolerances before widening scope.
- Invoice and delivery data arrive late or in different formats: budget week 1 for data cleanup.
