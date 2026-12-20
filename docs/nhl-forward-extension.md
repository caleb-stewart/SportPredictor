# NHL replay extension

## Plan fixed before scoring the extension

Use all 31 regular-season games dated December 15–18, 2026, following the
December 14 replay cutoff. Compare V4.1 Adaptive, the nine-input pooled and
full trial, and the 14-input pooled_full research rule. Reuse the 2026
weights, consensus test, full schedule adjustment and 0.5 home cutoff.
Require every game, including uncertain picks. No selection or tuning
on these four dates. Report correct counts, Brier score, changed decisions
and cumulative results for 2026 and 2025–26 season starts. Check against
the Home Lab replay and frozen earlier predictions before grading.

This is a retrospective extension. Production and other experiments
have already seen some of these results. The published trial must
continue grading only forecasts actually recorded before puck drop.

## Results through December 18

The original season-opening training and the December 14 Home Lab refit
differ. Reconstruct both and use the Home Lab refit for the main result.
The starting fits reproduced the earlier 535 games for eight components
and all three shot and possession offsets matched all 14,047 previous
games within 1e-10. Use the frozen regulation and penalty trial state,
updating each from previous dates only. The refit reproduced V4.1 on
all 31 additional games to within 1e-10. The only winner count that
changed between training boundaries was V4.1, from 16 to 17.

| Method | New / 31 | New Brier | Season / 566 | Recent / 1,878 | Recent Brier |
|---|---:|---:|---:|---:|---:|
| V4.1 | 17 | 0.25384 | 343 | 1,077 | 0.24092 |
| Nine pooled | 15 | 0.25465 | 344 | 1,083 | 0.24090 |
| Nine full | 16 | 0.25372 | 346 | 1,089 | 0.24022 |
| Fourteen pooled with timing | 16 | 0.25354 | 348 | 1,093 | 0.24017 |

The last method fell from 62.06% to 61.48% on this season. It corrected
one V4.1 miss and introduced two on the extra dates. Across both recent
seasons it reached 58.20%, 72 wins short of 1,165. Applying
scripts.forecast_audit.simultaneous to the three recent contrasts gives
a weekly 95% interval of −0.21 to +1.92 percentage points for its gain.
This excludes no earlier model selection bias. Keep the existing trial.

Run python -m scripts.nhl_forward_extension with the private V4 root
and an unused output directory. Requires archived schedules, frozen fits,
the pinned [jjerlee archive](https://huggingface.co/datasets/jjerlee/nhl-analytics)
and [MoneyPuck.com](https://moneypuck.com/data.htm) shots and team data.
The private research/extension-01 folder holds official.json.gz from the
Home Lab and teams.csv.gz whose raw digest matches the December 19
quality report. No archived replay counts as a live pick.
