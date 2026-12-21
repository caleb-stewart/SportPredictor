# December 19 and 20 replay

Before grading the additional variants, compare the first archived
V4.1 forecast, the aligned nine and fourteen inputs and the half adjustment
on all 18 verified games. Also compare V4.1 with the current version of
the historical replay. For the original forecast and Elo use its exact
saved schedule and the optional data available when it was issued.
Allow verified team results through the previous day for regulation,
penalties and timing. Freeze the extra detailed feeds through December 18.
Use the same availability for both days. Verify December 20 supplemental
values against the original pregame packet. Compare reconstructed methods
to actual private trial records wherever a complete pick existed. Never
replace a missing forecast or a fallback in those records.

The first forecasts and some outcomes were already reviewed. This
retrospective comparison measures how the snapshot correction would
have affected picks and extends the earlier historical performance
summary. It cannot be substituted for pregame scores.

## Results

All 18 first forecasts and historical V4.1 replays called the same
winners. The maximum shift in home probability was 1.918 percentage
points. Rebuilding the first forecasts from their original inputs matched
every component and weight. All seven probabilities from complete
comparison records matched to 1e-10.

| Method | New / 18 | 2026–27 / 584 | 2025–26 and 2026–27 / 1,896 | Recent Brier |
|---|---:|---:|---:|---:|
| V4.1 | 12 | 355 | 1,089 | 0.240654 |
| Nine | 13 | 359 | 1,102 | 0.239899 |
| Fourteen | 13 | 361 | 1,106 | 0.239863 |
| Half adjustment | 12 | 360 | 1,111 | 0.239910 |

The leading partial-season model (61.82%) is two correct outcomes short
of 363, the smallest count reaching 62%. The two-season leader (58.60%)
is 65 short of 1,176. These are different models. The last 18 games
use first-issue V4.1 and reconstructed alternatives. Previous games use
the [earlier replay protocol](nhl-forward-extension.md). Treat this
as a retrospective extension with different data availability at the
boundary. The real expanded trial retains 6 of 9 with seven fallbacks.

Run scripts.nhl_december_replay with the private V4 root, a new cache
directory and a new result directory. A preexisting cache must pass the
frozen digest check. No files are written to the live trial directories.
