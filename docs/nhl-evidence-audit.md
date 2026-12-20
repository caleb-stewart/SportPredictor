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
