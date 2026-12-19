"""Score goalie identity forecasts on identical team starts in the official NHL archive."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.nhl_consensus_replay import checked
from scripts.nhl_regulation import load
from scripts.nhl_shot_context import boxes
from scripts.nhl_shot_talent import PLAYERS, contributions, histories
from scripts.nhl_starter_projection import Choices, project

OFFICIAL = "4266db0ae26ad26ec0cf0e54c1855a31eb64f52be7d5141df81692c8e5a1d987"
PREVIOUS = "e3495bf3eacb7cbcd3822ee30bc42f41fb934c7c2e3c6a5dc495f522c318ec76"


def score(frame, records):
    def starter(key):
        gid, side = key
        ids = [r["playerId"] for r in records.get(gid, [])
               if r["gamesStarted"] == 1 and r["homeRoad"] == side and r["gameId"] == gid]
        return ids[0] if len(ids) == 1 else 0

    result = {}
    actual = pd.Series([starter(k) for k in frame.index], index=frame.index)
    for label, begin, end in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                              ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        schedule = frame.year.between(begin, end)
        eligible = schedule & actual.gt(0)
        matches = eligible & frame.learned.ge(0) & frame.model_pick.gt(0) & frame.v4_pick.gt(0)
        known = eligible & frame.proxy.gt(0)
        hits = {name: frame[name].eq(actual) for name in ("learned", "model_pick", "v4_pick")}
        result[label] = dict(scheduled=int(schedule.sum()), official=int(eligible.sum()),
                             verifiable_proxy=int(known.sum()), proxy_errors=int((known & frame.proxy.ne(actual)).sum()),
                             paired=int(matches.sum()), paired_hits={k: int((matches & v).sum()) for k, v in hits.items()},
                             all_official_hits={k: int((eligible & v).sum()) for k, v in hits.items()})
    return result


def run(root, dest):
    games = load(root)
    players, _ = boxes(root, games, contributions, PLAYERS)
    choices = Choices(len(games))
    histories(games, players, choices.record)
    index = pd.MultiIndex.from_product([games.index, ["H", "R"]], names=["game_id", "side"])
    proxy = players.xs(1, level="role").reset_index().drop_duplicates(["game", "home"])
    proxy["side"] = proxy.home.map({True: "H", False: "R"})
    observed = proxy.set_index(["game", "side"]).player.reindex(index, fill_value=0).to_numpy()
    years = np.repeat(games.year.to_numpy(), 2)
    project(choices, years, observed)
    frame = pd.DataFrame(dict(year=years, proxy=observed, learned=choices.picks), index=index)
    earlier = pd.read_csv(checked(root / "research/goalie-calibrated/rotation.csv", PREVIOUS),
                          index_col=["game_id", "side"])
    frame = frame.join(earlier[["model_pick", "v4_pick"]], validate="one_to_one")
    # No starter labels from this source are available to the new model.
    bundle = joblib.load(checked(root / "models/20261214/nhl/private.joblib", OFFICIAL))
    result = score(frame, bundle["goalies"])
    print(result, flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
