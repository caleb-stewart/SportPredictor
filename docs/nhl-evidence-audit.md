# Combining independent NHL evidence

## Evaluation plan

Use the frozen 14-input rule as the reference. Apply the previously
selected chance quality log-odds correction directly, separately add
the selected all-venue special teams correction, and try half of each
together. The scoring partnership screen retained V4.1, so apply no
fixed correction from that family.

Also test a logistic regression that learns which of the new signals help.
Start with the log odds of the 14-input rule and fit residuals for
chance quality, the independent shot classifier, all-venue power play,
projected skater production and retained scoring pairs. Fit on earlier
seasons once per year, using either all available seasons or the previous
three. Use a prior equivalent to the earlier ridge offset. Keep prior
probabilities when history is short. Treat these as exploratory.
Measure all variants across the usual three periods and report a
simultaneous weekly interval against the 14-input reference. Assess
the absolute 62% target separately using calendar-week block bootstrap
intervals, including V4.1 and the original 14-input reference. Report
a single method selected by the usual screen criteria alongside all
other methods. Do not promote any variant using retrospective evidence.

## December 20 results

| Method | Screen / 4,533 | Check / 3,936 | Recent / 1,878 | Current / 566 |
|---|---:|---:|---:|---:|
| V4.1 | 2,726 | 2,396 | 1,077 | 343 |
| Fourteen inputs | 2,729 | 2,393 | 1,093 | 348 |
| Chance quality | 2,742 | 2,384 | 1,092 | 348 |
| Special teams | 2,731 | 2,382 | 1,080 | 342 |
| Half of each | 2,722 | 2,388 | 1,099 | 348 |
| All prior seasons | 2,731 | 2,388 | 1,087 | 343 |
| Three prior seasons | 2,745 | 2,393 | 1,085 | 344 |

The screen selected three prior seasons. It matched the reference in
the check and fell eight short recently. The highest recent count,
half of each, gained six over the 14-input replay. All six came from
2025–26. Its paired 95% interval relative to that replay was −1.06 to
+1.70 percentage points. It lost in both earlier periods.

Resampling 38 calendar weeks 10,000 times, simultaneous 95% accuracy
intervals over these seven methods were 54.82–59.88% for V4.1,
55.67–60.73% for the reference and 55.99–61.05% for half of each.
The last method was 66 wins short of 1,165. The shorter current season
includes 12 weeks. Its 348/566 gives 61.48% with interval 56.61–66.35%.
These block estimates assume weeks are exchangeable and cannot account
for prior rounds of model exploration or future season changes.
There is no reliable 62% result here.

Run python -m scripts.nhl_evidence_audit using the private V4 root and
a new destination. Use the archived outputs of the [power-play](nhl-home-special-teams.md),
[partnership](nhl-scoring-networks.md) and [chance quality](nhl-latent-strength.md)
studies, including [MoneyPuck.com](https://moneypuck.com/data.htm) data.
