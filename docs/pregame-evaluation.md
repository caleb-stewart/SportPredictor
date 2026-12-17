# Pregame experiments in the NHL and WHL

## Plan frozen before fitting, December 17, 2026

Keep the private V4 picks, Elo trial, season models and published app untouched. Use the same regular-season games and report both wins and losses when a pick changes. These are exploratory replays. Previous studies have already inspected the evaluation years.

1. Check for a missing comparison near two minutes before the scheduled start. Use only games with saved picks, respect provider cooldowns, and keep the first valid observations and forecasts. An unknown starter stays unknown. Count incremental coverage separately.
2. Compare V4 with an adjustment for projected skater production, shared lineup experience, goalie form and workload. Use earlier games only, compute a full date of predictions before updating state, and shrink small samples. Keep actual game rosters out of historical forecasts. Separately track confirmed starters and availability through the existing timestamped comparison.
3. Train a separate regularized adjustment using games where the original V4 home probability is 45–55% inclusive. Score all games with V4 outside that range. Compare against the same inputs trained on all eligible games, a team-only close model, the player adjustment alone and unchanged V4. Report the close subset separately. The cutoff was motivated by earlier studies. Keep it fixed.
4. Measure accuracy, calibration and coverage at fixed favorite probabilities of 55%, 60% and 70%, including the complementary low-confidence games. Show all games first. Use 60% as the primary selection threshold. Always include the counts, and split by season. No thresholds are optimized on the replays.

Use the box archive from 2021–22. Start effect fitting in 2022–23 after a warm-up season. Refit before 2025–26 and 2026–27 on earlier seasons, then freeze a separate prospective model through December 14, 2026. Report unscreened results including failures. Track two consecutive 100-game checkpoints for operational review, plus the count of changed picks. No automatic promotion. Require fresh gains in winner accuracy and probability quality before considering a switch.
