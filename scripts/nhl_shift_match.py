"""Match audited NHL regulation shots with preceding changes from SportsDataverse."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import nhl_shot_context as shots
from scripts.nhl_home_special_teams import sources
from scripts.nhl_shot_talent import PLAYERS

MANIFEST = "c953a532ffdd4cf1b940aa4e3172e06a627ba183b84de8e193733b9f9456168f"
CODES = dict(zip(
    "Ducks Coyotes Bruins Sabres Flames Hurricanes Blackhawks Avalanche Jackets Stars Wings Oilers Panthers "
    "Kings Wild Canadiens Predators Devils Islanders Rangers Senators Flyers Penguins Sharks Kraken Blues "
    "Lightning Leafs Canucks Knights Capitals Jets Club Mammoth".split(),
    "ANA ARI BOS BUF CGY CAR CHI COL CBJ DAL DET EDM FLA LAK MIN MTL NSH NJD NYI NYR OTT PHI PIT SJS SEA "
    "STL TBL TOR VAN VGK WSH WPG UTA UTA".split(), strict=True))
SKATERS = [f"{side}{j}" for side in "ha" for j in range(5)]


def players(raw):
    if raw == "0":
        return set()
    ids = [int(x) for x in raw.split(",")]
    if not all(8000000 <= p < 9000000 for p in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid shift")
    return set(ids)


def match(changes, attempts, keepers):
    active = [set(), set()]
    i = 0
    for shot in attempts:
        # A substitution at the recorded second follows the shot.
        while i < len(changes) and changes[i][0] < shot[0]:
            _, side, on, off = changes[i]
            group = active[side]
            try:
                going, coming = players(off), players(on)
            except ValueError:
                return
            if not going <= group or coming & (group-going):
                return
            group.difference_update(going)
            group.update(coming)
            i += 1
        if len(active[0]) != 6 or len(active[1]) != 6 or active[0] & active[1]:
            continue
        _, attacking, shooter, goalie, *details = shot
        if (shooter not in active[attacking] or shooter in keepers or goalie not in keepers
                or goalie not in active[1-attacking]
                or any(len(side & keepers) != 1 for side in active)):
            continue
        yield [*details, *sorted(active[0]-keepers), *sorted(active[1]-keepers)]


def reconcile(game, data, x, prob):
    data = data[data.game_id.isin(game.index) & data.period.between(1, 3)].copy()
    team = data.event_team.str.rsplit(n=1).str[-1].map(CODES)
    data["side"] = team.ne(data.game_id.map(game.home_team)).astype(int)
    invalid = ((data.side.eq(1) & team.ne(data.game_id.map(game.away_team)))
               | data.game_date.ne(data.game_id.map(game.game_date.dt.strftime("%Y-%m-%d")))
               | data.duplicated(["game_id", "period", "game_seconds", "side"], keep=False)
               | ~data.period_seconds.between(0, 1200)
               | data.game_seconds.ne((data.period-1)*1200+data.period_seconds))
    data = data[~data.game_id.isin(data.game_id[invalid])]
    data = data.sort_values(["game_id", "period", "game_seconds"])
    changes = list(data[["game_seconds", "side", "ids_on", "ids_off"]].itertuples(index=False, name=None))
    blocks = data.groupby(["game_id", "period"], sort=False).indices
    keepers = set(x.goalieIdForShot.dropna().astype(int))
    keepers.discard(0)
    x = x.assign(xg=prob, side=1-x.isHomeTeam.astype(int), sign=2*x.isHomeTeam-1,
                 margin=(x.homeTeamGoals-x.awayTeamGoals).clip(-3, 3))
    x = x[x.homeSkatersOnIce.eq(5) & x.awaySkatersOnIce.eq(5)].sort_values(["game_id", "period", "time"])
    fields = ["game_id", "period", "sign", "margin", "goal", "xg"]
    attempts = list(x[["time", "side", *PLAYERS, *fields]].itertuples(index=False, name=None))
    rows = []
    for key, idx in x.groupby(["game_id", "period"], sort=False).indices.items():
        if key not in blocks:
            continue
        z = blocks[key]
        rows.extend(match(changes[z[0]:z[-1]+1], attempts[idx[0]:idx[-1]+1], keepers))
    out = pd.DataFrame(rows, columns=fields+SKATERS)
    counts = out.game_id.value_counts()
    good = counts.index[(counts >= 30) & (counts >= .8*x.game_id.value_counts().reindex(counts.index))]
    print(len(game), len(good), len(x), len(out), flush=True)
    if len(good) < .6*len(game):
        raise ValueError("Insufficient verified shifts")
    return out[out.game_id.isin(good)].copy()


def run(root, dest):
    folder = root/"research/shift-archive"
    manifest = shots.checked(folder/"inputs.sha256", MANIFEST)
    hashes = {Path(path).name:digest for digest, path in (r.split() for r in manifest.read_text().splitlines())}
    frame = sources(root)
    audit = {}
    def join(x, value):
        year = int(x.season.iloc[0])
        path = folder/f"shifts_{year+1}.parquet"
        data = pd.read_parquet(shots.checked(path, hashes[path.name]),
                               columns=["game_id", "game_date", "event_team", "period", "game_seconds",
                                        "period_seconds", "ids_on", "ids_off"])
        group = frame[frame.year.eq(year)]
        out = reconcile(group, data, x, value)
        audit[year] = dict(games=len(group), matched=out.game_id.nunique(), shots=len(out))
        return out.set_index("game_id").assign(sequence=out.groupby("game_id").cumcount().to_numpy()).set_index(
            "sequence", append=True)
    rows, _ = shots.boxes(root, frame, join, [*PLAYERS, "time"])
    dest.mkdir(exist_ok=False)
    rows.reset_index().to_parquet(dest/"matched.parquet", index=False)
    (dest/"coverage.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
