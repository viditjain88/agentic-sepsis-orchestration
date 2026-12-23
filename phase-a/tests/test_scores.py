import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scores import news2_score, qsofa_score, sirs_score  # noqa: E402


def row(**kw):
    base = dict(temp_c=36.8, heart_rate=70, resp_rate=14, sbp=125, spo2=98,
                gcs=15, on_oxygen=0, wbc=7.0)
    base.update(kw)
    return pd.DataFrame([base])


def test_healthy_scores_zero():
    d = row()
    assert sirs_score(d)[0] == 0
    assert qsofa_score(d)[0] == 0
    assert news2_score(d)[0] == 0


def test_sirs_all_criteria():
    d = row(temp_c=38.6, heart_rate=105, resp_rate=24, wbc=14.0)
    assert sirs_score(d)[0] == 4
    d = row(temp_c=35.5, wbc=3.0)  # low temp + low WBC
    assert sirs_score(d)[0] == 2


def test_qsofa_boundaries():
    assert qsofa_score(row(resp_rate=22))[0] == 1
    assert qsofa_score(row(resp_rate=21))[0] == 0
    assert qsofa_score(row(sbp=100))[0] == 1
    assert qsofa_score(row(sbp=101))[0] == 0
    assert qsofa_score(row(gcs=14))[0] == 1
    assert qsofa_score(row(resp_rate=26, sbp=88, gcs=12))[0] == 3


def test_news2_bands():
    assert news2_score(row(resp_rate=8))[0] == 3
    assert news2_score(row(resp_rate=10))[0] == 1
    assert news2_score(row(resp_rate=22))[0] == 2
    assert news2_score(row(resp_rate=26))[0] == 3
    assert news2_score(row(spo2=91))[0] == 3
    assert news2_score(row(spo2=94))[0] == 1
    assert news2_score(row(on_oxygen=1))[0] == 2
    assert news2_score(row(sbp=88))[0] == 3
    assert news2_score(row(sbp=105))[0] == 1
    assert news2_score(row(sbp=225))[0] == 3
    assert news2_score(row(heart_rate=38))[0] == 3
    assert news2_score(row(heart_rate=100))[0] == 1
    assert news2_score(row(heart_rate=120))[0] == 2
    assert news2_score(row(gcs=13))[0] == 3
    assert news2_score(row(temp_c=34.8))[0] == 3
    assert news2_score(row(temp_c=35.5))[0] == 1
    assert news2_score(row(temp_c=38.5))[0] == 1
    assert news2_score(row(temp_c=39.4))[0] == 2


def test_missing_inputs_score_zero():
    d = row(temp_c=np.nan, heart_rate=np.nan, resp_rate=np.nan, wbc=np.nan)
    assert sirs_score(d)[0] == 0
    assert news2_score(d)[0] == 0
