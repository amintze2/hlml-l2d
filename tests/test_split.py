import numpy as np
import pandas as pd
import pytest
from common import OUT
from split import make_split, scale_z

CFG = {"annotator_test_frac": 0.3, "comment_test_frac": 0.3, "val_frac": 0.1}


def check(rows, ref):
    s = {k: rows[rows["split"] == k] for k in ("train", "val", "test")}
    for a, b in [("train", "test"), ("val", "test"), ("train", "val")]:
        for col in ("annotator_id", "comment_id"):
            assert not set(s[a][col]) & set(s[b][col]), (a, b, col)
    assert all(len(v) for v in s.values())
    assert (rows.loc[rows.comment_id.isin(ref), "split"] == "unused").all()


def test_synthetic_split():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame({"annotator_id": rng.integers(0, 300, 9000), "comment_id": rng.integers(0, 900, 9000)})
    rows["split"], _ = make_split(rows, {1, 2, 3}, CFG, 0)
    check(rows, {1, 2, 3})
    again, _ = make_split(rows, {1, 2, 3}, CFG, 0)
    assert (again == rows["split"]).all()


def test_scaling_uses_training_annotators_only():
    z = pd.DataFrame({"annotator_id": [1, 2, 3], "age": [20., 40., 999.], "ideology": [1., 3., np.nan],
                      "education": [2., 4., 5.], "income": [1., 3., 2.]})
    out = scale_z(z, [1, 2])
    assert abs(out.age[:2].mean()) < 1e-9 and out.ideology[2] == 2.0


def test_real_split():
    p = OUT / "rows.parquet"
    if not p.exists() or "split" not in (rows := pd.read_parquet(p)):
        pytest.skip("split not built yet")
    c = pd.read_parquet(OUT / "comments.parquet")
    check(rows, set(c.loc[c.is_reference, "comment_id"]))
