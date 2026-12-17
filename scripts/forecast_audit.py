"""Compare frozen private forecasts and test equal-weight probability pooling on identical fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.season_trial import summarize

KEYS = ["year", "game_date", "home_win"]
CORE = ["v4", "season", "linked"]


def join(frame, other, labels):
    if not frame.index.is_unique or not other.index.is_unique or not frame[KEYS].equals(other[KEYS]):
        raise ValueError("Mismatched forecast games")
    if "v4" in other:
        np.testing.assert_allclose(frame.v4, other.v4, rtol=0, atol=1e-10)
    return frame.join(other[labels], validate="one_to_one")


def pool(frame):
    if frame[CORE].isna().any().any() or not ((frame[CORE] > 0) & (frame[CORE] < 1)).all().all():
        raise ValueError("Invalid component probabilities")
    out = frame.copy()
    out["pool"] = out[CORE].mean(axis=1)
    out["agreement"] = out[CORE].ge(0.5).nunique(axis=1) == 1
    out["confidence"] = np.maximum(out.pool, 1 - out.pool)
    return out


def bins(frame):
    correct = frame.pool.ge(0.5).eq(frame.home_win)
    result = {}
    for lo, hi in [(0.5, 0.55), (0.55, 0.60), (0.60, 0.70), (0.70, 1.01)]:
        subset = frame.confidence.ge(lo) & frame.confidence.lt(hi)
        result[str(lo)] = {
            "games": int(subset.sum()),
            "correct": int(correct[subset].sum()),
            "expected": float(frame.loc[subset, "confidence"].sum()),
        }
    return result


def simultaneous(frame, reference, methods):
    """Common 95% error radius over a fixed comparison family, resampling entire weeks."""
    base = frame[reference].ge(0.5).eq(frame.home_win).astype(int)
    delta = pd.DataFrame(
        {name: frame[name].ge(0.5).eq(frame.home_win).astype(int) - base for name in methods}
    )
    estimates = delta.mean().to_numpy()
    delta["games"] = 1
    blocks = delta.groupby(frame.game_date.dt.to_period("W")).sum().to_numpy()
    if len(blocks) < 8:
        return None
    rng = np.random.default_rng(42)
    # Multinomial counts are equivalent to drawing calendar weeks with replacement.
    counts = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=5000)
    draws = counts @ blocks
    errors = draws[:, :-1] / draws[:, [-1]] - estimates
    radius = np.quantile(np.max(np.abs(errors), axis=1), 0.95)
    return {
        k: {"delta": float(x), "low": float(x - radius), "high": float(x + radius)}
        for k, x in zip(methods, estimates, strict=True)
    }


def close_calls(frame, models):
    """Partition by V4 before evaluating the alternatives, keeping identical denominators."""
    groups = {}
    for name, mask in (("close", frame.v4.between(0.45, 0.55)), ("home", frame.v4.ge(0.70))):
        group = frame[mask]
        groups[name] = {"games": len(group), "correct": {}, "expected_home": {}}
        for model in models:
            groups[name]["correct"][model] = int(group[model].ge(0.5).eq(group.home_win).sum())
            if len(group):
                groups[name]["expected_home"][model] = float(group[model].mean())
    return groups


def window_results(frame):
    """Compare fits of the same feature family over the same complete sample."""
    labels = ["full", "six", "three", "decay"]
    if (
        not np.isfinite(frame[labels]).all().all()
        or not ((frame[labels] > 0) & (frame[labels] < 1)).all().all()
    ):
        raise ValueError("Invalid window forecasts")
    return summarize(frame, "full", labels[1:])["scores"]


def analyze(frame):
    names = ["season", "linked", "pool"]
    if "poisson" in frame:
        names.extend(["poisson", "goal_pool"])
    if "recent_age" in frame:
        names.extend(["recent_age", "recent_plain"])
    result = summarize(frame, "v4", names)
    result["simultaneous"] = simultaneous(frame, "v4", names)
    if "full" in frame:
        result["windows"] = window_results(frame)
    result["calibration"] = bins(frame)
    result["v4_subgroups"] = close_calls(frame, ["v4", *names])
    for tag, mask in (
        ("same", frame.agreement),
        ("different", ~frame.agreement),
        ("high", frame.confidence.ge(0.60)),
        ("close", frame.confidence.lt(0.55)),
    ):
        sample = frame[mask]
        if sample.empty:
            result[tag] = {"games": 0}
            continue
        correct = sample.pool.ge(0.5).eq(sample.home_win)
        result[tag] = {
            "games": len(sample),
            "confidence": float(sample.confidence.mean()),
            "accuracy": float(correct.mean()),
            "correct": int(correct.sum()),
            "v4_correct": int(sample.v4.ge(0.5).eq(sample.home_win).sum()),
        }
    if "v3_current" in frame:
        common = frame.dropna(subset=["v3_current"])
        if len(common):
            result["vs_replayed_v3"] = summarize(common, "v3_current", ["v4", *names])
            result["vs_replayed_v3"]["v4_subgroups"] = close_calls(common, ["v3_current", "v4", *names])
            result["vs_replayed_v3"]["simultaneous"] = simultaneous(common, "v3_current", ["v4", *names])
    return result


def run(root, season_directory, strength, development, dest):
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    results = {}

    def read(path):
        key = path.relative_to(root).as_posix()
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])

    original = {
        k: v
        for v, k in (
            line.split("  ", 1) for line in (root / "manifest-20261216.sha256").read_text().splitlines()
        )
    }
    for league in ("whl", "nhl"):
        report = {"credit": "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"}
        player = read(development / f"{league}.csv.gz")
        for split in ("development", "evaluation"):
            season = read(season_directory / league / f"{split}.csv")
            linked = read(strength / f"{league}-{split}.csv.gz")
            data = pool(join(season[KEYS + ["v4", "season"]], linked, ["linked"]))
            daily = root / "daily/20261214"
            goals = read(daily / "goals/final" / f"{league}-{split}.csv.gz").rename(
                columns={"pool": "goal_pool"}
            )
            data = join(data, goals, ["poisson", "goal_pool"])
            kind = "season" if league == "whl" else "linked"
            windows = read(daily / "windows/final" / f"{league}-{kind}-{split}.csv.gz").rename(
                columns={"all": "full"}
            )
            data = join(data, windows, ["full", "three", "six", "decay"])
            np.testing.assert_allclose(data.full, data[kind], rtol=0, atol=1e-10)
            if split == "evaluation":
                v3 = read(root / "baseline" / f"{league}-picks.csv")
                key = f"baseline/{league}-picks.csv"
                if hashes[key] != original[key]:
                    raise ValueError("Unexpected V3 file")
                data = join(data, v3, ["v3_current"])
                data = join(data, player[player.year >= 2025], ["recent_age", "recent_plain"])
            report[split] = analyze(data)
            report.setdefault("years", {}).update({str(y): analyze(f) for y, f in data.groupby("year")})
            data.to_csv(dest / f"{league}-{split}.csv.gz", compression={"method": "gzip", "mtime": 0})
        results[league] = report
    template = Path(__file__).with_name("templates") / "forecast-audit.html"
    display = {
        league: {"evaluation": report["evaluation"], **{k: report["years"][k] for k in ["2025", "2026"]}}
        for league, report in results.items()
    }
    payload = json.dumps(display, sort_keys=True, allow_nan=False).replace("<", r"\u003c")
    (dest / "forecast-audit.html").write_text(template.read_text().replace("__AUDIT_DATA__", payload))
    for name, item in (("report", results), ("inputs", hashes)):
        (dest / f"{name}.json").write_text(json.dumps(item, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    daily = args.root / "daily/20261214"
    run(
        args.root,
        args.root / "research/season-final",
        daily / "strength/final",
        daily / "development/pilot",
        args.dest,
    )
