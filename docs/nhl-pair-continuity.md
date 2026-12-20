# NHL pair continuity

## Protocol before scoring

Use actual five-on-five combinations from the [shift study](nhl-shift-impact.md)
to estimate how previous lineup changes affect the next result. Each
shot contributes ten distinct pairs per side. Within each game normalize
exposure by the number of shots. This measures share of shot involvement
and does not assume constant activity per minute.

Project the next game from the previous three eligible games. Measure
how much that projection differs from the preceding ten games and
measure pair concentration and previous playing experience. Count pair
history across trades, weight with a 180-day half-life and shrink towards
zero with 150 attempts. Compare projected shot, chance and goal shares
above the team mean of the corresponding games. This last comparison
controls for team performance but can still reflect individual skill.

Test continuity, pair performance, the difference in pair performance
between projected and previous lineups, and the combined features.
Require five earlier eligible games per team per season. Retain prior
forecasts elsewhere. Fit log-odds offsets on earlier seasons only.
Select separately against V4.1 and the expanded half-adjustment using
the same screen, periods, metrics and uncertainty calculations as the
shift study. No changes to live predictions based on this evaluation.
