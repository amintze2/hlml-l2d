"""Step 9: train every (source x variant x seed) L2D model and save test predictions."""
import copy

import numpy as np
import pandas as pd
import torch

from common import OUT, SOURCES, VARIANTS, base_parser, digest, is_done, load_config, mark_done, write_parquet
from model import L2DPop, l2d_loss, system_accuracy, vote_correct


def add_targets(rows, comments):
    """Per-row q_{s} (training target), eval_q_{s} (evaluation label) and w_{s} for each available source."""
    c = comments.set_index("comment_id")
    for s in SOURCES:
        if f"q_{s}" not in c:
            continue
        rows[f"q_{s}"] = rows["comment_id"].map(c[f"q_{s}"])
        # The crowd is evaluated and weighted with the row's own vote left out.
        rows[f"eval_q_{s}"] = rows["q_A_loo"] if s == "A" else rows[f"q_{s}"]
        rows[f"w_{s}"] = vote_correct(rows[f"eval_q_{s}"], rows["vote"])
    return rows


def z_for_variant(z, variant, seed):
    """z: (annotators, D). Shuffled is a random cyclic shift, so nobody keeps their own row."""
    if variant == "popavg":
        return np.zeros_like(z)
    if variant == "shuffled":
        order = np.random.default_rng(1000 + seed).permutation(len(z))
        out = np.empty_like(z)
        out[order] = z[np.roll(order, 1)]
        return out
    return z


def train_one(data, cfg, seed, optimizer=torch.optim.Adam):
    """data: {split: dict(e, z, q, w, eval_q)} of tensors. Returns (model, best val accuracy, best epoch, epochs)."""
    torch.manual_seed(seed)
    tr, va = data["train"], data["val"]
    model = L2DPop(tr["e"].shape[1], tr["z"].shape[1], cfg["hidden"])
    opt = optimizer(model.parameters(), lr=cfg["lr"])
    best, best_epoch, state = -1.0, 0, None
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(tr["q"])).split(cfg["batch_size"]):
            opt.zero_grad()
            l2d_loss(model(tr["e"][idx], tr["z"][idx]), tr["q"][idx], tr["w"][idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            g = model(va["e"], va["z"]).numpy()
        acc = system_accuracy(g, va["eval_q"].numpy(), va["w"].numpy())[0].mean()
        if acc > best + 1e-6:
            best, best_epoch, state = acc, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(state)
    return model.eval(), float(best), best_epoch, epoch


def main():
    p = base_parser(__doc__)
    p.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    args = p.parse_args()
    conf = load_config(); cfg = conf["train"]
    seeds = conf["seeds"] if args.seed is None else [args.seed]
    torch.set_num_threads(2)
    rows = add_targets(pd.read_parquet(OUT / "rows.parquet"), pd.read_parquet(OUT / "comments.parquet"))
    rows = rows[rows["split"] != "unused"].reset_index(drop=True)
    zdf = pd.read_parquet(OUT / "z.parquet")
    emb = np.load(OUT / "embeddings.npy")
    e_pos = pd.Series(np.arange(len(emb)), index=np.load(OUT / "embedding_ids.npy"))[rows["comment_id"]].values
    z_pos = pd.Series(np.arange(len(zdf)), index=zdf["annotator_id"])[rows["annotator_id"]].values
    Z = zdf.drop(columns="annotator_id").values.astype(np.float32)
    test = rows["split"].values == "test"
    e_test = torch.from_numpy(emb[e_pos[test]])

    for s in args.sources:
        if f"q_{s}" not in rows or rows[f"q_{s}"].notna().sum() == 0:
            print(f"source {s}: no labels yet, skipped"); continue
        cols = [f"q_{s}", f"eval_q_{s}", f"w_{s}"]
        labeled = rows[f"q_{s}"].notna().values
        key0 = digest(cfg, conf["embed"], rows[["comment_id", "annotator_id", "split"] + cols], zdf)
        for v in args.variants:
            for seed in seeds:
                name = f"{s}_{v}_{seed}"; path = OUT / "preds" / f"{name}.parquet"
                key = digest(key0, v, seed)
                if not args.force and is_done(f"train_{name}", key, path):
                    continue
                Zv = z_for_variant(Z, v, seed)
                data = {}
                for sp in ("train", "val"):
                    m = labeled & (rows["split"].values == sp)
                    data[sp] = {"e": torch.from_numpy(emb[e_pos[m]]), "z": torch.from_numpy(Zv[z_pos[m]])}
                    for k, col in zip(("q", "eval_q", "w"), cols):
                        data[sp][k] = torch.tensor(rows.loc[m, col].values, dtype=torch.float32)
                model, best, be, ep = train_one(data, cfg, seed)
                with torch.no_grad():
                    g = model(e_test, torch.from_numpy(Zv[z_pos[test]])).numpy()
                pred = rows.loc[test, ["comment_id", "annotator_id"]].reset_index(drop=True)
                pred[["g0", "g1", "g_perp"]] = g
                write_parquet(pred, path)
                mark_done(f"train_{name}", key)
                print(f"{name}: val acc {best:.4f} at epoch {be} (stopped {ep})", flush=True)


if __name__ == "__main__":
    main()
