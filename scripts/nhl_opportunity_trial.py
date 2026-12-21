"""Issue the frozen opportunity forecast on the Home Lab using only the standard library."""
import math
import os
from pathlib import Path
import sys

from scripts import nhl_expanded_trial as trial
from scripts.nhl_refresh_trial import update


def predict(nine, extra, spec):
    inputs = dict(nine["inputs"])
    inputs.update(replace_slow_win=extra["replace_slow_win"], slow_credit=extra["slow_credit"],
                  discipline=update(inputs["likelihood"], extra["discipline"]))
    if len(inputs) != 12 or tuple(spec["members"]) != (*trial.nine.NAMES, "replace_slow_win",
                                                       "slow_credit", "discipline"):
        raise ValueError("Wrong twelve-member rule")
    values = [inputs[k] for k in spec["members"]]
    if not all(type(v) in (int, float) and 0 < v < 1 for v in values):
        raise ValueError("Invalid forecast")
    if sum(p >= .5 for p in values) in (0, 12):
        if nine["route"] != "unanimous":
            raise ValueError("Missing time adjustment")
        p, route = nine["full"], "unanimous"
    else:
        z = sum(w*math.log(v/(1-v)) for w, v in zip(spec["weights"]["2026"], values, strict=True))
        p, route = update(.5, z), "split"
    shift = extra["constant"] + extra["favorite"]*math.log(p/(1-p))
    result = update(p, shift)
    if not 0 < result < 1:
        raise ValueError("Invalid opportunity correction")
    return p, result, route


RULE = trial.Rule("opportunity-1", "c6c5eb9efbc52a0b7c02927647916d44cc612b9bb33f0ac3e6c75ac0df3d77b8",
                  ("baseline", "nine", "twelve", "opportunity"), "nhl-opportunity-trial",
                  ("teams", "events", "penalties"), predict, "2026-12-21", "opportunity",
                  "reduced-01/report.json")


if __name__ == "__main__":
    os.umask(0o077)
    root = Path.home()/".local/share/sportpredictor/v4"
    if "--verify" in sys.argv:
        from scripts.nhl_expanded_verify import verify
        manifest = max((root/"backups").glob("????????T??????Z.sha256"))
        print(manifest.name, "verified NHL opportunity trial", verify(root, manifest.read_text(), RULE))
    else:
        trial.run(root/"daily/20261214", sys.stdin.buffer.read(), Path("combination.json").read_bytes(),
                  Path("report.json").read_bytes(), "--probe" in sys.argv, RULE)
