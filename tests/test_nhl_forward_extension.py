import numpy as np
import pandas as pd
import pytest

from scripts.nhl_forward_extension import METHODS, MODELS, consensus, grade
from services.nhl_combination import NAMES


def test_consensus_uses_every_member():
    values = dict.fromkeys(MODELS, .55)
    weights = np.full(len(values), 1 / len(values))
    assert consensus(values, weights, .47) == .47
    extra = next(k for k in MODELS if k not in NAMES)
    values[extra] = .38
    assert .5 < consensus(values, weights, .47) < .55
    values[extra] = np.nan
    with pytest.raises(ValueError):
        consensus(values, weights, .47)


def test_every_game_counts_with_paired_changes_and_rounded_target():
    data = pd.DataFrame({k: [.55, .45, .51, .5] for k in METHODS})
    data["home_win"] = [1, 1, 0, 1]
    data["full"] = [.49, .55, .45, .5]
    result = grade(data)
    assert result["likelihood"]["shortfall"] == 1
    assert result["full"]["correct"] == 3
    assert result["full"]["gained"] == 2 and result["full"]["lost"] == 1
    assert result["full"]["shortfall"] == 0
    with pytest.raises(ValueError):
        grade(pd.concat([data, data]))
    data.loc[1, "pooled"] = np.nan
    with pytest.raises(ValueError):
        grade(data)
