# NHL supplementary data delays

The [expanded pregame trial](nhl-expanded-trial.md) uses verified NHL
scores and team statistics as they arrive. The more detailed shot,
special teams and penalty feeds may still be missing the last completed
date. Replay the 566 archived games from 2026–27 through December 18
with the same nine inputs, timing adjustment and official final history,
withholding one or two additional calendar days from all seven extra
features together. Earlier training seasons stay unchanged. Forecast
queries carry no observations and retain the actual scheduled date for
goalie rotation. All zero-delay components must match the pinned archives
and both resulting probabilities within 1e-10 before grading.

| Method | Additional days missing | Correct / 566 | Picks changed from zero delay | Log loss |
|---|---:|---:|---:|---:|
| V4.1 | 0 | 343 | 0 | 0.658616 |
| Nine members | 0 | 346 | 0 | 0.657387 |
| Fourteen members | 0 | 348 | 0 | 0.657583 |
| Fourteen members | 1 | 349 | 1 | 0.657515 |
| Fourteen members | 2 | 348 | 2 | 0.657535 |
| Half adjustment | 0 | 348 | 0 | 0.656870 |
| Half adjustment | 1 | 348 | 2 | 0.656916 |
| Half adjustment | 2 | 345 | 7 | 0.656891 |

The one-day lag in the first packet had a small effect in this simulation.
The one extra win for the unadjusted fourteen does not justify deliberately
delaying feeds. Real gaps can affect only some teams or sources. The
simulation cannot evaluate those cases or replace actual pregame records.

Run scripts.nhl_feed_delay with the private V4 root and an unused output
directory. The December 20 archived schedule provides a verified bridge to
the pinned data. Its later games have no role in fitting or grading.
A second build of the first live packet reproduced every field for all
nine games except the new generation timestamp.
