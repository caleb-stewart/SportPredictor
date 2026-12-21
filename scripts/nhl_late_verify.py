"""Recompute late starter probabilities and grade using the verified schedule snapshot."""
import datetime as dt
import json
import os
from pathlib import Path
import re

from scripts import nhl_late_starters as late
from scripts.nhl_expanded_verify import verify


def reconstruct(daily, record, raw):
    if late.digest(raw)!=record["schedule"]:
        raise ValueError("Schedule changed")
    row, = [r for r in late.fixtures(raw) if r["game_id"]==record["game_id"]]
    evaluated = late.stamp(record["evaluated"])
    issued = late.stamp(record["issued"])
    if not evaluated <= issued or not late.eligible(row,issued):
        raise ValueError("Late or invalid receipt")
    expected = late.create(daily,row,evaluated)
    if not expected or dict(expected,issued=record["issued"],schedule=record["schedule"])!=record:
        raise ValueError("Forecast or evidence changed")


def review(root):
    reference = root/"research/opportunity/review"
    audit = json.loads((reference/"latest.json").read_bytes())
    manifest = max((root/"backups").glob("????????T??????Z.sha256"))
    raw = manifest.read_bytes()
    if manifest.name!=audit["manifest"] or late.digest(raw)!=audit["manifest_sha256"]:
        raise ValueError("Starter review requires the matching opportunity review")
    verify(root,raw.decode(),late.RULE)
    schedule = audit["schedule"]
    if not re.fullmatch("[a-f0-9]{64}",schedule):
        raise ValueError("Invalid review schedule")
    snapshot = json.loads((reference/(schedule+".json")).read_bytes())["rows"].encode()
    if late.digest(snapshot)!=schedule:
        raise ValueError("Review schedule changed")
    late.fixtures(snapshot)
    rows = [g for g in json.loads(snapshot) if g["game_id"]>2026020585]
    entries = {}
    for line in raw.decode().splitlines():
        checksum, name = line.split("  ",1)
        path = Path(name)
        if path in entries:
            raise ValueError("Duplicate evidence")
        entries[path] = checksum

    def load(path):
        data = (root/path).read_bytes()
        if late.digest(data)!=entries.get(path):
            raise ValueError("Missing or changed evidence")
        return json.loads(data)

    folder = late.DAILY/late.FOLDER
    picks = {}
    for path in entries:
        if path.parent!=folder or not path.name.startswith("pick-"):
            continue
        record = load(path)
        gid = record["game_id"]
        if path.name!=f"pick-{gid}.json" or not re.fullmatch("[a-f0-9]{64}",record["schedule"]):
            raise ValueError("Invalid late receipt")
        load(late.DAILY/late.RULE.folder/path.name)
        load(late.DAILY/"online-picks"/f"nhl-{gid}.json")
        proof = record["player_evidence"]
        if proof:
            for name in ("player-trial","comparisons"):
                load(late.DAILY/name/f"nhl-{gid}.json")
            stamp = late.stamp(proof["observed"]).astimezone(dt.UTC)
            load(late.DAILY/"lineups"/f"nhl-{gid}"/stamp.strftime("%Y%m%dT%H%M%S%fZ.json"))
        data = load(folder/(record["schedule"]+".json"))["rows"].encode()
        reconstruct(root/late.DAILY,record,data)
        picks[gid] = record
    result = late.grade(rows,picks)
    result.update(manifest=manifest.name,schedule=schedule,receipts=len(picks),asof=audit["asof"],
                  expected=759,remaining=759-result["finals"])
    dest = root/"research/late-starters"
    dest.mkdir(parents=True,exist_ok=True)
    saved = dest/(manifest.stem+"-"+schedule+".json")
    if not saved.exists():
        late.save(saved,result)
    if json.loads(saved.read_bytes())!=result:
        raise ValueError("Report changed")
    late.save(dest/"latest.json",result,True)
    print("Verified late starters",len(picks),"receipts",result["finals"],"finals",result["missing"])


if __name__ == "__main__":
    os.umask(0o077)
    review(Path.home()/".local/share/sportpredictor/v4")
