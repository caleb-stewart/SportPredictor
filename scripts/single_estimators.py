"""Compare stand-alone estimators on identical chronological hockey inputs."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import LinearSVC

from scripts.offseason_replay import verify
from scripts.rating_lab import analyze, load, replay, save, variants
from services.hockey_ratings import alternative
from services.hockey_season import season_features
from services.schedule_strength import adjusted

KINDS = (
    "ridge",
    "sparse",
    "lda",
    "qda",
    "svm",
    "quadratic",
    "spline",
    "rbf",
    "neural",
    "forest",
    "goal_margin",
)


def estimator(kind):
    if kind == "ridge":
        return LogisticRegression(C=0.001, max_iter=1000)
    if kind == "sparse":
        return LogisticRegression(penalty="l1", solver="liblinear", C=0.04, random_state=42, max_iter=1000)
    if kind == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if kind == "qda":
        return QuadraticDiscriminantAnalysis(reg_param=0.4)
    if kind == "svm":
        return LinearSVC(C=0.01, dual=False, random_state=42)
    if kind == "quadratic":
        return make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LogisticRegression(C=0.001, max_iter=1000)
        )
    if kind == "spline":
        return make_pipeline(
            SplineTransformer(n_knots=5, degree=2, include_bias=False),
            LogisticRegression(C=0.15, max_iter=1000),
        )
    if kind == "rbf":
        return make_pipeline(
            RBFSampler(gamma=0.02, n_components=160, random_state=42),
            LogisticRegression(C=0.5, max_iter=1000),
        )
    if kind == "neural":
        return MLPClassifier(
            hidden_layer_sizes=(8,),
            activation="tanh",
            solver="lbfgs",
            random_state=42,
            alpha=30,
            max_iter=400,
        )
    if kind == "forest":
        return ExtraTreesClassifier(
            n_estimators=100, min_samples_leaf=90, max_features=0.75, random_state=42, n_jobs=1
        )
    if kind == "goal_margin":
        return Ridge(alpha=200)
    raise ValueError(kind)


def fit_predict(name, train, test, cols):
    kind = name.split("__")[1]
    m = make_pipeline(StandardScaler(), estimator(kind))
    if kind == "goal_margin":
        m.fit(train[cols], train.margin_target)
        # Convert predicted margins to a win probability with a past-only fit.
        link = LogisticRegression().fit(m.predict(train[cols])[:, None], train.home_win)
        return link.predict_proba(m.predict(test[cols])[:, None])[:, 1]
    m.fit(train[cols], train.home_win)
    if kind == "svm":
        return expit(2 * m.decision_function(test[cols]))
    return m.predict_proba(test[cols])[:, 1]


def plans(league):
    cols = variants(league)
    arms = {"standard": "single", "linked": "linked"}
    arms.update({"slow": "replace_slow_win"} if league == "nhl" else {"season": "season"})
    return {a + "__" + method: cols[key] for a, key in arms.items() for method in KINDS}


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("nhl", "whl"):
        bundle, frame, ref = load(root, league)
        games = bundle["games"]
        frame = frame.join(adjusted(games)).join(alternative(games)).join(season_features(games))
        frame["margin_target"] = np.clip((games.home_goal_count - games.away_goal_count).to_numpy(), -4, 4)
        data = replay(frame, ref, plans(league), fit_predict)
        report[league] = analyze(data)
        report[league]["credit"] = "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, len(data), report[league]["choice"], flush=True)
    save(dest, manifest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
