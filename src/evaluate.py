"""Step 10: metrics, baselines, group analysis (Q1), cross-source (Q2), set O (Q3)."""
import json

import numpy as np
import pandas as pd

from common import OUT, SOURCES, VARIANTS, base_parser, load_config
from model import system_accuracy
from train import add_targets

TAB = OUT / "tables"


def save(df, name, index=False):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=index)
    df.to_latex(TAB / f"{name}.tex", index=index, float_format="%.4f", escape=True)


def summarize(df, by, values):
    """Mean and std over seeds."""
    g = df.groupby(by, sort=False)[values].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def groups(t):
    """name -> boolean mask over test rows."""
    out = {("race", c.removeprefix("annotator_race_")): t[c].values.astype(bool)
           for c in t if c.startswith("annotator_race_")}
    for col in ("gender", "ideology"):
        for v in t[f"annotator_{col}"].dropna().unique():
            out[(col, v)] = (t[f"annotator_{col}"] == v).values
    out[("membership", "in-group")] = (t["ingroup"] == 1).values
    out[("membership", "out-of-group")] = ((t["ingroup"] == 0) & (t["target_mappable"] == 1)).values
    out[("membership", "no mappable target")] = (t["target_mappable"] == 0).values
    return out


def main():
    base_parser(__doc__).parse_args()
    seeds = load_config()["seeds"]
    rows = add_targets(pd.read_parquet(OUT / "rows.parquet"), pd.read_parquet(OUT / "comments.parquet"))
    t = rows[rows["split"] == "test"].reset_index(drop=True)
    have = [s for s in SOURCES if f"q_{s}" in t and t[f"q_{s}"].notna().any()]
    G = {}
    for s in have:
        for v in VARIANTS:
            for seed in seeds:
                p = OUT / "preds" / f"{s}_{v}_{seed}.parquet"
                if not p.exists():
                    continue
                d = pd.read_parquet(p)
                assert (d[["comment_id", "annotator_id"]].values == t[["comment_id", "annotator_id"]].values).all()
                G[s, v, seed] = d[["g0", "g1", "g_perp"]].values
    have = [s for s in have if any(k[0] == s for k in G)]
    label = {s: (t[f"eval_q_{s}"].values, t[f"w_{s}"].values, t[f"q_{s}"].notna().values) for s in have}

    main_, cross, curve, grp = [], [], [], []
    masks = groups(t)
    for (s, v, seed), g in G.items():
        for e in have:
            q, w, ok = label[e]
            acc, defer = system_accuracy(g[ok], q[ok], w[ok])
            cross.append({"trained_on": s, "variant": v, "evaluated_on": e, "seed": seed,
                          "acc": acc.mean(), "defer": defer.mean()})
        q, w, ok = label[s]
        g, q, w = g[ok], q[ok], w[ok]
        acc, defer = system_accuracy(g, q, w)
        never = g.copy(); never[:, 2] = -np.inf
        clf = system_accuracy(never, q, w)[0].mean()
        main_.append({"source": s, "variant": v, "seed": seed, "acc": acc.mean(), "defer_rate": defer.mean(),
                      "clf_only": clf, "annotator_only": w.mean()})
        # An offset b on g_perp; choosing b by quantile gives the same deferral rates for every seed.
        margin = g[:, :2].max(axis=1) - g[:, 2]
        for r in np.linspace(0, 1, 21):
            b = -np.inf if r == 0 else np.quantile(margin, r) + 1e-9
            gb = g.copy(); gb[:, 2] = -np.inf if r == 0 else g[:, 2] + b
            a, d = system_accuracy(gb, q, w)
            curve.append({"source": s, "variant": v, "seed": seed, "target_rate": r, "defer_rate": d.mean(), "acc": a.mean()})
        for (kind, name), m in masks.items():
            m = m[ok]
            if m.sum():
                grp.append({"source": s, "variant": v, "seed": seed, "kind": kind, "group": name, "n": int(m.sum()),
                            "defer_rate": defer[m].mean(), "acc": acc[m].mean(), "annotator_acc": w[m].mean()})

    main_ = pd.DataFrame(main_)
    M = summarize(main_, ["source", "variant"], ["acc", "defer_rate", "clf_only", "annotator_only"])
    save(M, "main_metrics")
    piv = main_.pivot_table(index=["source", "seed"], columns="variant", values="acc").reset_index()
    for v in VARIANTS:
        if v not in piv: piv[v] = np.nan
    piv["delta_pop_popavg"] = piv["pop"] - piv["popavg"]
    piv["delta_pop_shuffled"] = piv["pop"] - piv["shuffled"]
    D = summarize(piv, ["source"], ["delta_pop_popavg", "delta_pop_shuffled"]); save(D, "delta")
    X = summarize(pd.DataFrame(cross), ["trained_on", "variant", "evaluated_on"], ["acc", "defer"]); save(X, "cross_source")
    C = summarize(pd.DataFrame(curve), ["source", "variant", "target_rate"], ["defer_rate", "acc"]); save(C, "curves")
    grp = pd.DataFrame(grp)
    Gp = summarize(grp, ["source", "variant", "kind", "group", "n"], ["defer_rate", "acc", "annotator_acc"]); save(Gp, "groups")
    results = {"n_test": len(t), "main": M.to_dict("records"), "delta": D.to_dict("records"), "cross": X.to_dict("records")}

    if "A" in have and "C" in have:
        ok = t["q_C"].notna().values & (t["vote"] != 1).values
        vote = (t["vote"] == 2).values
        O = ok & ((t["q_A_loo"] > 0.5).values != vote) & ((t["q_C"] > 0.5).values == vote)
        q3 = []
        for (s, v, seed), g in G.items():
            defer = g[:, 2] >= g[:, :2].max(axis=1)
            q3.append({"trained_on": s, "variant": v, "seed": seed, "defer_on_O": defer[O].mean(), "defer_elsewhere": defer[ok & ~O].mean()})
        Q = summarize(pd.DataFrame(q3), ["trained_on", "variant"], ["defer_on_O", "defer_elsewhere"]); save(Q, "q3")
        print(f"\nQ3: |O| = {O.sum()} of {ok.sum()} test rows with a yes/no vote\n", Q.round(4).to_string(index=False))
        results["q3"] = {"n_O": int(O.sum()), "table": Q.to_dict("records")}
        # Models differ in how often they defer overall, so also compare O at equal overall rates.
        qm = []
        for (s, v, seed), g in G.items():
            margin = g[:, :2].max(axis=1) - g[:, 2]
            for r in (0.1, 0.2, 0.3, 0.4, 0.5):
                d = margin <= np.quantile(margin[ok], r)
                qm.append({"trained_on": s, "variant": v, "seed": seed, "overall_rate": r, "defer_on_O": d[O].mean()})
        Qm = summarize(pd.DataFrame(qm), ["trained_on", "variant", "overall_rate"], ["defer_on_O"]); save(Qm, "q3_matched")
        results["q3_matched"] = Qm.to_dict("records")
        print("\nQ3 at equal overall deferral rates (deferral rate on O)\n",
              Qm.pivot_table(index=["trained_on", "variant"], columns="overall_rate", values="defer_on_O_mean").round(3).to_string())
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    print(f"\ntest rows: {len(t)}\n", M.round(4).to_string(index=False))
    print("\nper-seed accuracy (pop vs popavg vs shuffled)\n", piv.round(4).to_string(index=False))
    print("\ndelta\n", D.round(4).to_string(index=False))
    if len(have) > 1:
        print("\ncross-source\n", X.round(4).to_string(index=False))
    show = Gp[Gp.variant.isin(["pop", "popavg"])]
    print("\ngroups\n", show.pivot_table(index=["source", "kind", "group", "n"], columns="variant", values="defer_rate_mean", sort=False).round(3).to_string())
    for r in M.itertuples():
        if r.acc_mean < max(r.clf_only_mean, r.annotator_only_mean) - 1e-4:
            print(f"WARNING: {r.source}/{r.variant} ({r.acc_mean:.4f}) is below its better baseline")
    for r in D.itertuples():
        if r.delta_pop_shuffled_mean < -(r.delta_pop_shuffled_std or 0):
            print(f"WARNING: source {r.source}: shuffled z beats pop by more than seed noise")


if __name__ == "__main__":
    main()
