import numpy as np
import pandas as pd
import pytest

from scripts.nhl_starter_deadlines import simulate, BASES


def test_unchanged_fallback_and_separate_skater_shift():
    frame = pd.DataFrame({k:[.51,.51] for k in BASES})
    effects = np.array([[0.,0.],[-.2,.3]])
    output = simulate(frame,effects)
    for k in BASES:
        assert output[k+"_goalie"].iloc[0]==output[k+"_joint"].iloc[0]==.51
        assert output[k+"_goalie"].iloc[1]<.5<output[k+"_joint"].iloc[1]
    with pytest.raises(ValueError):
        simulate(frame,effects[:1])
