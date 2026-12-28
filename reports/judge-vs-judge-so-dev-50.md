# Judge-judge vs judge-human agreement (so-dev-50)

A high judge-vs-human agreement number tells you the judge tracks your labels. It
does not tell you the judge is free of a bias it shares with other judges. The
paper "Agreement Is Not Alignment" (Amazon, 2026) reports that LLM judges can
agree with each other more than with humans, so agreement can hide shared bias.

This checks whether that effect shows up on this repo's own data. It reuses two
existing judgement runs on the same held-out faithfulness items (no new API
calls): Claude Haiku 5.5 and Claude Sonnet 5.5, prompt v1, effort low, against the
pre-registered human labels.

## Result (paired on the 47 items where all three have a valid label)

| comparison | Cohen's kappa [95% CI] | accuracy [95% CI] |
| --- | --- | --- |
| Haiku vs human | 0.730 [0.505, 0.910] | 0.872 [0.766, 0.957] |
| Sonnet vs human | 0.816 [0.612, 0.956] | 0.915 [0.830, 0.979] |
| Haiku vs Sonnet | 0.730 [0.505, 0.912] | 0.872 [0.766, 0.957] |

On this data the effect does not appear. The two judges do not agree with each
other more than with the humans: judge-to-judge kappa (0.730) sits at the lower
judge-to-human kappa, and Sonnet tracks the humans best (0.816), above the
judge-to-judge agreement.

The sample is small (47 items) and the confidence intervals are wide and overlap,
so this is one honest check on one task, not a refutation of the paper. The point
holds either way: measure judge-to-judge agreement next to judge-to-human on your
own set rather than assuming shared bias is present or absent.

Three items are dropped because Haiku's output did not parse into a label on them;
the comparison is paired on the 47 items all three scored.

## Reproduce

```bash
python scripts/judge_vs_judge.py \
  --human reports/2026-10-30-judge-items-so-dev-50/labels.csv \
  --judge-a reports/2026-10-30-judge-haiku-so-dev-50  --name-a Haiku \
  --judge-b reports/2026-10-30-judge-sonnet-so-dev-50 --name-b Sonnet
```

Kappa, accuracy and the percentile bootstrap (B = 10000, seed 0) match
`eval/judge/agreement.py`.
