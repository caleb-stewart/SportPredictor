"""Estimate player development and defensive signals from archived prior seasons only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.compare_hockey_history import paired_interval
from scripts.development_source import WARMUP, WHL, checked, digest
from scripts.offseason_replay import metrics, rosters, validate_games, verify
from scripts.player_replay import dataset
from services.player_development import experiment, growth, newcomer_rate, player_check


def load_reports(folder, league, *, earlier=False):
    hashes = {}
    seasons = {}
    events = {}
    born = {}
    for kind in ["whl"] if league == "whl" else ["bios", "realtime"]:
        for year in WARMUP | WHL if earlier else WHL:
            if kind == "realtime" and year < 2023:
                continue
            rows = {}
            total = None
            while total is None or len(rows) < total:
                path = folder / f"{kind}-{year}-{len(rows)}.json"
                raw = path.read_bytes()
                hashes[path.name] = hashlib.sha256(raw).hexdigest()
                packet = json.loads(raw)
                page = checked(packet["page"], kind, year, len(rows))
                if packet["sha256"] != digest(page) or (total is not None and total != page["total"]):
                    raise ValueError("Invalid source digest or page count")
                total = page["total"]
                for p in page["rows"]:
                    pid = p["id"]
                    if pid in rows or (p.get("born") and born.setdefault(pid, p["born"]) != p["born"]):
                        raise ValueError("Duplicate or inconsistent identity")
                    rows[pid] = p
            if kind == "realtime":
                if rows.keys() != seasons[year].keys() or any(
                    p["gp"] != seasons[year][pid]["gp"] for pid, p in rows.items()
                ):
                    raise ValueError("Unmatched NHL season totals")
                events[year] = rows
            else:
                seasons[year] = rows
    return seasons, events, hashes


def summary(frame, names):
    def stats(sample):
        result = metrics(sample.rename(columns={"v4": "reference"}), ["reference", *names])
        if "paired" in result:
            result["age_vs_plain"] = paired_interval(sample, "recent_plain", "recent_age")
            result["against_net"] = {
                n: paired_interval(sample, "net", n) for n in ["net_opponent", "net_combined"]
            }
        return result

    recent = frame[frame.year >= 2025]
    eligible = recent[recent.eligible]
    return {
        "all": stats(recent),
        "eligible": stats(eligible),
        "rolling": stats(eligible[eligible.usable]),
        "early": stats(eligible[(eligible.home_games < 20) & (eligible.away_games < 20)]),
        "years": {str(y): stats(f) for y, f in frame[frame.eligible].groupby("year")},
    }


def run(root, dest, source=None):
    manifest = {"baseline": verify(root), "boxes": {}, "reports": {}}
    report = {}
    dest.mkdir(parents=True, exist_ok=False)
    for league in ("whl", "nhl"):
        games, picks = dataset(root, league)
        validate_games(games)
        boxes, audit, hashes = rosters(
            root, league, games, source["boxes"][league] if source is not None else None, scoring=True
        )
        if audit["identity"]["same_day_flags"] or audit["identity"]["surname_flags"]:
            raise ValueError("Review skater identities before continuing")
        manifest["boxes"][league] = hashes
        seasons, events, pages = load_reports(root / "daily/20261214/development-sources", league)
        manifest["reports"].update(pages)
        frame, details, names = experiment(games, boxes, picks, seasons, events, league)
        last = details["2026"]
        spec = {
            "league": league,
            "season": 2026,
            "through": "2026-12-14",
            "v4": manifest["baseline"][f"models/20261214/{league}/private.joblib"],
            "ages": growth(seasons, 2026, league)[0],
            "replacement": newcomer_rate(seasons, 2026),
            "omitted": last["omitted"],
            "clubs": {t: v.get("events", 0) for t, v in last["teams"].items()},
            "plain": last["recent_plain"]["weights"]["plain_prior"],
            "age": last["recent_age"]["weights"]["age_prior"],
        }
        (dest / f"{league}-spec.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
        report[league] = {
            "audit": audit,
            "season_checks": details,
            "player_scoring": player_check(seasons, league),
            "credit": "NHL and MoneyPuck.com"
            if league == "nhl"
            else "Official statistics provided by Western Hockey League (leaguestat.com), powered by HockeyTech.com",
            **summary(frame, names),
        }
        frame.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, audit["coverage"], report[league]["eligible"]["games"], flush=True)
    if source is not None and source != manifest:
        raise ValueError("Different research snapshot")
    for key, obj in [("inputs", manifest), ("report", report)]:
        (dest / f"{key}.json").write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest, json.loads(args.inputs.read_text()) if args.inputs else None)
