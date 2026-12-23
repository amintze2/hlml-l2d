"""Step 4: pooled model fit by EM, and leave-one-out posteriors (ground truth A)."""
import json

import numpy as np
import pandas as pd

from common import OUT, base_parser, digest, is_done, load_config, mark_done, write_parquet


def _softmax(logits):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def posterior(C, rho, pi):
    return _softmax(np.log(rho) + C @ np.log(pi).T)


def fit_pooled(C, smoothing=1.0, max_iter=500, tol=1e-6):
    """C: (N, 3) vote counts (no, unclear, yes). Returns rho (2,), pi (2, 3), q (N, 2)."""
    C = np.asarray(C, dtype=float)
    q1 = (C[:, 2] + 0.5) / (C[:, 0] + C[:, 2] + 1.0)
    q = np.stack([1 - q1, q1], axis=1)
    for it in range(max_iter):
        rho = q.mean(axis=0)
        counts = q.T @ C
        pi = (counts + smoothing) / (counts.sum(axis=1, keepdims=True) + 3 * smoothing)
        new = posterior(C, rho, pi)
        delta = np.abs(new - q).max()
        q = new
        if delta < tol:
            break
    else:
        print(f"WARNING: EM stopped at max_iter with delta={delta:.2e}")
    return rho, pi, q


def loo_posterior(C_n, vote, rho, pi):
    """P(class) for each row with that annotator's own vote removed (no refit).

    C_n: (R, 3) counts of the row's comment; vote: (R,) the row's own vote."""
    C_n = np.atleast_2d(np.asarray(C_n, dtype=float)).copy()
    C_n[np.arange(len(C_n)), np.atleast_1d(vote)] -= 1
    assert (C_n >= 0).all()
    return posterior(C_n, rho, pi)


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config()["crowd"]
    rows = pd.read_parquet(OUT / "rows.parquet")
    comments = pd.read_parquet(OUT / "comments.parquet")
    cols = ["c_no", "c_unclear", "c_yes"]
    key = digest(cfg, rows[["comment_id", "vote"]])
    if not args.force and "q_A_loo" in rows and "q_A" in comments and is_done("crowd", key, OUT / "crowd_params.json"):
        print("crowd_truth: cached"); return
    rho, pi, q = fit_pooled(comments[cols].values, cfg["smoothing"], cfg["max_iter"], cfg["tol"])
    assert pi[1, 2] > pi[0, 2], "classes look swapped"
    comments["q_A"] = q[:, 1]
    C_n = comments.set_index("comment_id")[cols].loc[rows["comment_id"]].values
    rows["q_A_loo"] = loo_posterior(C_n, rows["vote"].values, rho, pi)[:, 1]
    print("rho", rho.round(3)); print("pi (rows: not hate, hate; cols: no, unclear, yes)\n", pi.round(3))
    print("P(hate)>0.5 for", round((comments.q_A > .5).mean(), 3), "of comments")
    (OUT / "crowd_params.json").write_text(json.dumps({"rho": rho.tolist(), "pi": pi.tolist()}, indent=1))
    write_parquet(comments, OUT / "comments.parquet")
    write_parquet(rows, OUT / "rows.parquet")
    mark_done("crowd", key)


if __name__ == "__main__":
    main()
