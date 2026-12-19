"""Save and grade private NHL consensus forecasts. Standard library, no DB or website writes."""
import datetime as dt
import email.utils
import fcntl
import gzip
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from services.pregame_consensus import PARTNERS, MARKET, combine, quote

BEGIN = dt.datetime(2026, 12, 19, 20, 30, tzinfo=dt.UTC)
END = "2027-07-01"
VERSION = "v4.1-adaptive-20261214"
SPEC = "bb909fa68a6886b00fd3d6bbbb7e3f708ecbe33794def17f630b6bbf5664a8bd"
MODEL = "4266db0ae26ad26ec0cf0e54c1855a31eb64f52be7d5141df81692c8e5a1d987"
WEIGHTS = {"likelihood": 0, "quarter": .25, "half": .5, "three_quarters": .75, "market": 1.}
IDENTITY = ("game_id", "game_date", "home_team_id", "away_team_id")


def save(path, obj, mutable=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(json.dumps(obj, allow_nan=False, sort_keys=True).encode())
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            if mutable:
                name.replace(path)
            else:
                os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def stamp(raw):
    value = dt.datetime.fromisoformat(raw)
    if not value.tzinfo:
        raise ValueError("Missing timezone")
    return value


def start(game):
    return stamp(game["scheduled_time_utc"])


def aligned(pick, game):
    return (all(pick[k] == game[k] for k in IDENTITY) and start(pick) == start(game)
            and stamp(pick["issued"]) <= start(game) - dt.timedelta(minutes=10))


def extract(payload, game, country, observed):
    partner = payload["bettingPartner"]
    updated = stamp(payload["lastUpdatedUTC"])
    if (partner["name"] != PARTNERS[country] or partner["country"] != ("USA" if country == "US" else "CAN")
            or not updated <= observed <= start(game) - dt.timedelta(minutes=10)):
        return None
    rows = [r for r in payload["games"] if r["gameId"] == game["game_id"]]
    if len(rows) != 1 or rows[0]["gameType"] != 2 or stamp(rows[0]["startTimeUTC"]) != start(game):
        return None
    sides = []
    for side in ("home", "away"):
        team = rows[0][side + "Team"]
        lines = [r["value"] for r in team.get("odds", []) if r["description"] == MARKET and not r.get("qualifier")]
        if team["id"] != game[side + "_team_id"] or len(lines) != 1:
            return None
        sides.extend(lines)
    return quote(*sides, updated, start(game))


def fetch(folder, country):
    endpoint = "CA" if country == "CAN" else "US"
    with urlopen(f"https://api-web.nhle.com/v1/partner-game/{endpoint}/now", timeout=10) as response:
        raw = response.read(2_000_000)
    observed = dt.datetime.now(dt.UTC)
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    file = folder / (digest + ".json")
    if not file.exists():
        save(file, {"observed": observed.isoformat(), "country": country, "raw": raw.decode()})
    return data, observed, digest


def delay(error, now):
    if isinstance(error, HTTPError):
        if error.code in (401, 403):
            return 86400
        if error.code == 429:
            retry = error.headers.get("Retry-After", "")
            if retry.isdigit():
                return max(3600, int(retry))
            try:
                return max(3600, email.utils.parsedate_to_datetime(retry).timestamp() - now)
            except (ValueError, TypeError, OverflowError):
                return 3600
    return 900


def observations(daily, folder):
    cooldown = folder / "cooldowns.json"
    state = json.loads(cooldown.read_bytes()) if cooldown.exists() else {}
    global_state = json.loads((daily / "cooldowns.json").read_bytes())
    if max(state.get("until", 0), global_state.get("nhl", 0)) > time.time():
        return {}
    feeds = {}
    for country in PARTNERS:
        try:
            if feeds:
                time.sleep(1.2)
            feeds[country] = fetch(folder, country)
        except (OSError, ValueError) as error:
            now = time.time()
            save(cooldown, {"until": now + delay(error, now), "error": type(error).__name__}, True)
            break
    return feeds


def freeze(game, record, feeds, now):
    if (record["model"] != MODEL or record["spec"] != SPEC or record["league_id"] != 4
            or not aligned(record, game) or not record["features_through"] < game["game_date"]
            or not stamp(record["issued"]) <= now or game["provider_final"] or game["provider_pending_final"]
            or any(game.get(side + "_goal_count") is not None for side in ("home", "away"))
            or not dt.timedelta(minutes=10) <= start(game) - now <= dt.timedelta(minutes=70)):
        return None
    markets = {}
    for country, (payload, observed, digest) in feeds.items():
        try:
            p = extract(payload, game, country, observed)
        except (KeyError, ValueError, TypeError):
            continue
        if p is not None and observed <= now:
            markets[country] = dict(home=p, observed=observed.isoformat(), digest=digest)
    base = record["probabilities"]["likelihood"]
    values = [x["home"] for x in markets.values()]
    return {**{k: game[k] for k in (*IDENTITY, "scheduled_time_utc")}, "issued": now.isoformat(),
            "base_version": VERSION, "base_issued": record["issued"], "markets": markets,
            "predictions": {k: combine(base, values, weight) for k, weight in WEIGHTS.items()}}


def review(folder, games):
    total = covered = matched = 0
    correct = dict.fromkeys(WEIGHTS, 0)
    brier = dict.fromkeys(WEIGHTS, 0.)
    missing = []
    for game in games:
        if (not game["provider_final"] or game["provider_pending_final"] or not game["verified_stats"]
                or None in (game["home_goal_count"], game["away_goal_count"])
                or game["home_goal_count"] == game["away_goal_count"]):
            continue
        total += 1
        path = folder / f"pick-{game['game_id']}.json"
        pick = json.loads(path.read_bytes()) if path.exists() else None
        if not pick or not aligned(pick, game) or pick["base_version"] != VERSION:
            missing.append(game["game_id"])
            continue
        covered += 1
        matched += int(bool(pick["markets"]))
        outcome = game["home_goal_count"] > game["away_goal_count"]
        for k in WEIGHTS:
            p = pick["predictions"][k]
            correct[k] += int((p >= .5) == outcome)
            brier[k] += (p - outcome)**2
    return dict(finals=total, covered=covered, missing=missing, with_market=matched, correct=correct,
                accuracy={k: v / total for k, v in correct.items()} if total else {},
                brier={k: v / covered for k, v in brier.items()} if covered else {})


def run(daily, folder):
    latest = json.loads((daily / "latest.json").read_bytes())
    now = dt.datetime.now(dt.UTC)
    if not 0 <= (now - stamp(latest["asof"])).total_seconds() <= 1800:
        raise ValueError("Schedule stale")
    digest = latest["schedule"]
    raw = gzip.decompress((daily / "schedules" / f"{digest}.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Invalid schedule")
    games = [g for g in json.loads(raw) if g["league_id"] == 4 and g["scheduled_time_utc"]
             and start(g) >= BEGIN and g["game_date"] < END]
    if len({g["game_id"] for g in games}) != len(games):
        raise ValueError("Duplicate game")
    pending = [g for g in games if 600 <= (start(g) - now).total_seconds() <= 4200
               and not (folder / f"pick-{g['game_id']}.json").exists()]
    feeds = observations(daily, folder) if pending else {}
    for g in pending:
        source = daily / "online-picks" / f"nhl-{g['game_id']}.json"
        if source.exists():
            pick = freeze(g, json.loads(source.read_bytes()), feeds, dt.datetime.now(dt.UTC))
            if pick:
                save(folder / f"pick-{g['game_id']}.json", dict(pick, schedule=digest))
    report = review(folder, games)
    report.update(asof=now.isoformat(), scheduled=len(games), receipts=len(list(folder.glob("pick-*.json"))))
    save(folder / "latest.json", report, True)
    print(report)


if __name__ == "__main__":
    os.umask(0o077)
    daily = Path.home() / ".local/share/sportpredictor/v4/daily/20261214"
    folder = daily / "nhl-consensus"
    folder.mkdir(exist_ok=True)
    with (folder / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(daily, folder)
