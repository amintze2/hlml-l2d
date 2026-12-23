"""Step 3: two-way annotator x comment split, and train-only scaling of z."""
import json

import numpy as np
import pandas as pd

from common import OUT, base_parser, digest, is_done, load_config, mark_done, write_parquet


def assign(ids, test_frac, val_frac, rng):
    """Series id -> train/val/test; val is a fraction of the non-test ids."""
    ids = rng.permutation(np.sort(np.asarray(ids)))
    n_test = round(len(ids) * test_frac)
    n_val = round((len(ids) - n_test) * val_frac)
    lab = np.array(["train"] * len(ids), dtype=object)
    lab[:n_test] = "test"
    lab[n_test:n_test + n_val] = "val"
    return pd.Series(lab, index=ids)


def make_split(rows, reference_ids, cfg, seed):
    """Returns (row split labels, annotator assignment)."""
    rng = np.random.default_rng(seed)
    ann = assign(rows["annotator_id"].unique(), cfg["annotator_test_frac"], cfg["val_frac"], rng)
    usable = rows.loc[~rows["comment_id"].isin(reference_ids), "comment_id"].unique()
    com = assign(usable, cfg["comment_test_frac"], cfg["val_frac"], rng)
    a = rows["annotator_id"].map(ann)
    c = rows["comment_id"].map(com)  # NaN for reference comments
    return a.where(a == c, "unused"), ann


def scale_z(z, train_ids):
    """Fill missing ordinals with the training mean; standardize age (missing -> 0)."""
    z = z.copy()
    tr = z["annotator_id"].isin(train_ids)
    z["age"] = ((z["age"] - z.loc[tr, "age"].mean()) / z.loc[tr, "age"].std()).fillna(0.0)
    for c in ["ideology", "education", "income"]:
        z[c] = z[c].fillna(z.loc[tr, c].mean())
    assert not z.isna().any().any()
    return z


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config()
    seed = cfg["seed"] if args.seed is None else args.seed
    thr = cfg["split"]["reference_min_ratings"]
    if thr is None:
        raise SystemExit("CHECKPOINT: set split.reference_min_ratings in config.yaml first.")
    rows = pd.read_parquet(OUT / "rows.parquet")
    comments = pd.read_parquet(OUT / "comments.parquet")
    raw = pd.read_parquet(OUT / "annotators_raw.parquet")
    key = digest(cfg["split"], seed, rows[["comment_id", "annotator_id"]], raw)
    if not args.force and "split" in rows and is_done("split", key, OUT / "z.parquet"):
        print("split: cached"); return

    comments["is_reference"] = comments["J"] >= thr
    ref = comments.loc[comments["is_reference"], "comment_id"]
    rows["split"], ann = make_split(rows, set(ref), cfg["split"], seed)
    print(f"{len(ref)} reference comments ({rows.comment_id.isin(ref).sum()} rows) excluded")
    print(rows.groupby("split").agg(rows=("vote", "size"), comments=("comment_id", "nunique"),
                                    annotators=("annotator_id", "nunique")).to_string())
    z = scale_z(raw, ann.index[ann == "train"])
    assert list(z.columns[1:]) == json.loads((OUT / "z_columns.json").read_text())
    write_parquet(z, OUT / "z.parquet")
    write_parquet(comments, OUT / "comments.parquet")
    write_parquet(rows, OUT / "rows.parquet")
    mark_done("split", key)


if __name__ == "__main__":
    main()
