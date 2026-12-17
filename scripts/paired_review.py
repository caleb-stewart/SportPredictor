"""First-write review blocks for prospectively recorded private hockey variants."""

import datetime as dt
import json
import math

import pandas as pd

from scripts.season_trial import same_fixture, summarize
from scripts.shadow_hockey_v4 import first_write
from scripts.v4_review import TARGET


def app_capture(path, game):
    if not path.exists():
        return None
    row = json.loads(path.read_bytes())
    if (
        not same_fixture(row, game)
        or not row.get("model_version")
        or not isinstance(row["home_pick"], bool)
        or not 0 <= row["probability"] <= 1
        or not dt.datetime.fromisoformat(row["predicted"])
        <= dt.datetime.fromisoformat(row["observed"])
        < dt.datetime.fromisoformat(row["scheduled"])
    ):
        return None
    return row


def compare(records, methods, reference="v4"):
    values = []
    for item in records:
        row = {
            "game_date": pd.Timestamp(item["game_date"]),
            "home_win": item["home_win"],
            **item["probabilities"],
        }
        if reference == "app":
            row.update(app=item["app"]["probability"], app_pick=item["app"]["home_pick"])
        values.append(row)
    report = summarize(pd.DataFrame(values), reference, methods)
    for method in methods:
        stats = report["scores"][method]
        stats["disagreements"] = stats["gained"] + stats["lost"]
    return report


def checkpoint(folder, league, digest, records, methods, *, size=TARGET):
    """Freeze the first two disjoint blocks. Late corrections never rewrite a block."""
    by_id = {r["game_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate review game")
    output = {"target_per_block": size, "blocks": []}
    seen = set()
    for number in (1, 2):
        remaining = [r for r in records if r["game_id"] not in seen]
        path = folder / "reviews" / f"{league}-{number}.json"
        if not path.exists() and len(remaining) >= size:
            selected = sorted(
                remaining, key=lambda r: (dt.datetime.fromisoformat(r["scheduled"]), r["game_id"])
            )[:size]
            path.parent.mkdir(parents=True, exist_ok=True)
            first_write(
                path,
                {
                    "league": league,
                    "spec": digest,
                    "number": number,
                    "created": dt.datetime.now(dt.UTC).isoformat(),
                    "games": selected,
                    "result": compare(selected, methods),
                },
            )
        if not path.exists():
            output.update(status="collecting", next_block=number, remaining=size - len(remaining))
            return output
        frozen = json.loads(path.read_bytes())
        games = frozen["games"]
        ids = {g["game_id"] for g in games}
        if (
            len(games) != size
            or len(ids) != size
            or seen.intersection(ids)
            or frozen["league"] != league
            or frozen["spec"] != digest
            or frozen["number"] != number
            or any(by_id.get(r["game_id"]) != r for r in games)
            or frozen["result"] != compare(games, methods)
        ):
            output.update(status="recheck_results", block=number)
            return output
        seen.update(ids)
        output["blocks"].append({"number": number, "file": path.name, "result": frozen["result"]})
    output.update(status="ready_for_review", remaining=0)
    return output


def review(folder, league, digest, records, methods):
    for r in records:
        if any(
            not math.isfinite(r["probabilities"][k]) or not 0 <= r["probabilities"][k] <= 1
            for k in ["v4", *methods]
        ):
            raise ValueError("Invalid trial probabilities")
    result = {"review": checkpoint(folder, league, digest, records, methods)}
    if records:
        result["comparison"] = compare(records, methods)
    if league == "whl":
        versions = sorted({r["app"]["model_version"] for r in records if r["app"]})
        result["vs_app"] = {}
        for version in versions:
            sample = [r for r in records if r["app"] and r["app"]["model_version"] == version]
            result["vs_app"][version] = compare(sample, ["v4", *methods], "app")
        result["missing_app"] = sum(1 for r in records if not r["app"])
    return result
