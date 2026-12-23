"""Side check, not part of the main pipeline: do the results change with plain SGD instead of Adam?

  sgd_check.py --source A     train every variant x seed x learning rate for one source
  sgd_check.py --report       pick each learning rate on validation accuracy and compare with Adam
"""
import numpy as np
import pandas as pd
import torch

from common import OUT, SOURCES, VARIANTS, base_parser, load_config
from model import system_accuracy
from train import add_targets, train_one, z_for_variant

DIR = OUT / "sgd_check"
LRS = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0]


def load():
    rows = add_targets(pd.read_parquet(OUT / "rows.parquet"), pd.read_parquet(OUT / "comments.parquet"))
    return rows[rows["split"] != "unused"].reset_index(drop=True)


def score(g, t, s):
    """Test metrics for one model on its own source, plus deferral on set O."""
    q, w = t[f"eval_q_{s}"].values, t[f"w_{s}"].values
    acc, defer = system_accuracy(g, q, w)
    never = g.copy(); never[:, 2] = -np.inf
    ok = (t["vote"] != 1).values; vote = (t["vote"] == 2).values
    O = ok & ((t["q_A_loo"] > .5).values != vote) & ((t["q_C"] > .5).values == vote)
    margin = g[:, :2].max(axis=1) - g[:, 2]
    return {"acc": acc.mean(), "defer_rate": defer.mean(), "never_defer": system_accuracy(never, q, w)[0].mean(),
            "defer_on_O": defer[O].mean(), "defer_on_O_at_20pct": (margin <= np.quantile(margin[ok], .2))[O].mean()}


def run(s):
    conf = load_config(); torch.set_num_threads(2)
    rows = load(); sp = rows["split"].values
    zdf = pd.read_parquet(OUT / "z.parquet"); Z = zdf.drop(columns="annotator_id").values.astype(np.float32)
    emb = np.load(OUT / "embeddings.npy")
    ep = pd.Series(np.arange(len(emb)), index=np.load(OUT / "embedding_ids.npy"))[rows["comment_id"]].values
    zp = pd.Series(np.arange(len(zdf)), index=zdf["annotator_id"])[rows["annotator_id"]].values
    path = DIR / f"{s}.csv"
    old = pd.read_csv(path) if path.exists() else None
    done = set(zip(old.variant, old.seed, old.lr)) if old is not None else set()
    out = []
    for v in VARIANTS:
        for seed in conf["seeds"]:
            Zv = z_for_variant(Z, v, seed)
            data = {k: {"e": torch.from_numpy(emb[ep[sp == k]]), "z": torch.from_numpy(Zv[zp[sp == k]]),
                        **{a: torch.tensor(rows.loc[sp == k, f"{c}_{s}"].values, dtype=torch.float32)
                           for a, c in (("q", "q"), ("eval_q", "eval_q"), ("w", "w"))}} for k in ("train", "val", "test")}
            for lr in LRS:
                if (v, seed, lr) in done:
                    continue
                m, val, best, last = train_one(data, {**conf["train"], "lr": lr}, seed, torch.optim.SGD)
                with torch.no_grad():
                    g = m(data["test"]["e"], data["test"]["z"]).numpy()
                if not np.isfinite(g).all():
                    print("diverged:", s, v, seed, lr); continue
                out.append({"source": s, "variant": v, "seed": seed, "lr": lr, "val": val, "best_epoch": best,
                            "epochs": last, **score(g, rows[sp == "test"], s)})
    DIR.mkdir(exist_ok=True)
    pd.concat([old, pd.DataFrame(out)]).to_csv(path, index=False)


def report():
    d = pd.concat([pd.read_csv(DIR / f"{s}.csv") for s in SOURCES])
    print("mean by learning rate\n", d.groupby(["source", "lr"])[["val", "acc", "defer_rate", "best_epoch", "epochs"]].mean().round(4).to_string())
    val = d.groupby(["source", "variant", "lr"])["val"].mean().reset_index()
    pick = val.loc[val.groupby(["source", "variant"])["val"].idxmax(), ["source", "variant", "lr"]]
    sgd = d.merge(pick).assign(optimizer="SGD")
    rows = load(); t = rows[rows["split"] == "test"]
    adam = pd.DataFrame([{"optimizer": "Adam", "source": s, "variant": v, "seed": k, "lr": load_config()["train"]["lr"],
                          **score(pd.read_parquet(OUT / f"preds/{s}_{v}_{k}.parquet")[["g0", "g1", "g_perp"]].values, t, s)}
                         for s in SOURCES for v in VARIANTS for k in load_config()["seeds"]])
    a = pd.concat([adam, sgd])
    cols = ["acc", "defer_rate", "never_defer", "defer_on_O", "defer_on_O_at_20pct"]
    T = a.groupby(["source", "variant", "optimizer", "lr"])[cols].mean().round(4); T["acc_std"] = a.groupby(["source", "variant", "optimizer", "lr"])["acc"].std().round(4)
    T.to_csv(DIR / "comparison.csv"); print("\n", T.to_string())
    p = a.pivot_table(index=["optimizer", "source", "seed"], columns="variant", values="acc")
    D = pd.DataFrame({"pop-popavg": p["pop"] - p["popavg"], "pop-shuffled": p["pop"] - p["shuffled"]})
    D = D.groupby(["source", "optimizer"]).agg(["mean", "std"]).round(4); D.to_csv(DIR / "delta.csv"); print("\n", D.to_string())


if __name__ == "__main__":
    ap = base_parser(__doc__); ap.add_argument("--source", choices=SOURCES); ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    report() if args.report else run(args.source)
