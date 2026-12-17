"""Build a self-contained aggregate report. No game or player records are embedded."""

import argparse
import json
from pathlib import Path


def payload(review, gap, shared=None):
    out = {"gap": gap}
    for league, report in review.items():
        labels = {k: tag for tag, family in report["families"].items() for k in family}
        if set(labels) | {"v4"} != set(report["all"]["scores"]):
            raise ValueError("Missing report configuration")
        out[league] = {
            "families": labels,
            "distinct": report["distinct"],
            "walk": report["walk"],
            "choice": report["chosen"],
            "years": {},
        }
        if shared:
            out[league]["transfer"] = {
                key: {name: stats["correct"] for name, stats in shared[league][key]["scores"].items()}
                for key in ("screen", "check", "recent")
            }
            for key, table in out[league]["transfer"].items():
                if table["v4"] != report[key]["scores"]["v4"]["correct"]:
                    raise ValueError("Unmatched transfer reference")
        for key in gap:
            data = report[key]

            def row(name, s, sample=data):
                ci = sample["intervals"].get(name)
                interval = [round(ci[k] * 100, 3) for k in ("low", "high")] if ci else []
                return [
                    s["correct"],
                    round(s["log_loss"], 7),
                    round(s["brier"], 7),
                    s["gained"],
                    s["lost"],
                    *interval,
                ]

            out[league][key] = {
                "n": data["scores"]["v4"]["games"],
                "blocks": data.get("checkpoints"),
                "rows": {name: row(name, s) for name, s in data["scores"].items()},
            }
        for y, year in report["years"].items():
            out[league]["years"][y] = {k: r["correct"] - year["v4"]["correct"] for k, r in year.items()}
    return json.dumps(out, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


def run(review, gap, dest, shared=None):
    template = Path(__file__).with_name("templates") / "rating-lab.html"
    data = payload(
        json.loads(review.read_bytes()),
        json.loads(gap.read_bytes()),
        json.loads(shared.read_bytes()) if shared else None,
    )
    dest.write_text(template.read_text().replace("__RESULTS__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("gap", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shared", type=Path)
    args = parser.parse_args()
    run(args.review, args.gap, args.dest, args.shared)
