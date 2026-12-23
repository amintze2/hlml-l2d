"""PDF figures for the report, and outputs/disagreements.md. Reads tables written by evaluate.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, SOURCES, base_parser, load_config

FIG, TAB = OUT / "figures", OUT / "tables"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {"A": "A. Crowd", "B": "B. LLM", "C": "C. LLM, targeted group"}
VNAMES = {"pop": "Pop", "popavg": "Pop-Avg", "shuffled": "Shuffled z"}
PALETTE = {"pop": "#257de0", "popavg": "#f47230", "shuffled": "#00b894"}
MARK = {"pop": "o", "popavg": "s", "shuffled": "^"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def curves():
    d = pd.read_csv(TAB / "curves.csv"); m = pd.read_csv(TAB / "main_metrics.csv")
    src = [s for s in SOURCES if s in set(d.source)]
    fig, axes = plt.subplots(1, len(src), figsize=(3.4 * len(src) + 0.6, 3.2), squeeze=False)
    for ax, s in zip(axes[0], src):
        for v in ("pop", "popavg"):
            c = d[(d.source == s) & (d.variant == v)]
            ax.plot(c.defer_rate_mean, c.acc_mean, color=PALETTE[v], lw=2, label=VNAMES[v], ls="-" if v == "pop" else "--")
            ax.fill_between(c.defer_rate_mean, c.acc_mean - c.acc_std, c.acc_mean + c.acc_std, color=PALETTE[v], alpha=.15, lw=0)
            r = m[(m.source == s) & (m.variant == v)].iloc[0]
            ax.plot(r.defer_rate_mean, r.acc_mean, MARK[v], color=PALETTE[v], ms=8, mec="white", mew=1.5, zorder=5)
        ax.set(title=NAMES[s], xlabel="Deferral rate", xlim=(0, 1))
    axes[0][0].set_ylabel("System accuracy")
    axes[0][0].legend(loc="lower left")
    fig.tight_layout(); save(fig, "accuracy_vs_deferral")


def delta():
    d = pd.read_csv(TAB / "delta.csv")
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.bar(range(len(d)), d.delta_pop_popavg_mean, yerr=d.delta_pop_popavg_std, width=.5, color=PALETTE["pop"],
           error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 4})
    ax.axhline(0, color=INK2, lw=1); ax.grid(axis="x", visible=False)
    ax.set_xticks(range(len(d)), [NAMES[s].replace(", ", ",\n") for s in d.source])
    ax.set_ylabel("Accuracy, Pop minus Pop-Avg")
    save(fig, "delta_by_source")


def group_rates():
    d = pd.read_csv(TAB / "groups.csv")
    d = d[d.n >= 100]  # smaller groups are in groups.csv but too noisy to plot
    order = ["extremely_liberal", "liberal", "slightly_liberal", "neutral", "slightly_conservative", "conservative",
             "extremely_conservative", "no_opinion"]
    keys = [("membership", g) for g in ("in-group", "out-of-group")] + [("gender", g) for g in ("female", "male")]
    keys += [("race", g) for g in d[d.kind == "race"].group.unique()] + [("ideology", g) for g in order]
    src = [s for s in ("A", "B") if s in set(d.source)]
    fig, axes = plt.subplots(1, len(src), figsize=(3.6 * len(src) + 1.4, 5), sharey=True, sharex=True, squeeze=False)
    for ax, s in zip(axes[0], src):
        for off, v in ((-.15, "pop"), (.15, "popavg")):
            x = d[(d.source == s) & (d.variant == v)].set_index(["kind", "group"]).reindex(keys)
            ax.errorbar(x.defer_rate_mean, np.arange(len(keys)) + off, xerr=x.defer_rate_std, fmt=MARK[v], ms=6,
                        color=PALETTE[v], elinewidth=1, label=VNAMES[v])
        for i in range(1, len(keys)):
            if keys[i][0] != keys[i - 1][0]:
                ax.axhline(i - .5, color=INK2, lw=.6)
        ax.grid(axis="y", visible=False); ax.set(title=f"Trained on {NAMES[s]}", xlabel="Deferral rate")
    axes[0][0].set_yticks(range(len(keys)), [g.replace("_", " ").capitalize() for _, g in keys])
    axes[0][0].invert_yaxis()
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.55, -.05))
    fig.tight_layout(); save(fig, "deferral_by_group")


def q3():
    if not (TAB / "q3.csv").exists():
        print("figures: no Q3 table yet"); return
    d = pd.read_csv(TAB / "q3.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3))
    for off, v in ((-.17, "pop"), (.17, "popavg")):
        x = d[d.variant == v].set_index("trained_on").loc[["A", "C"]]
        b = ax.bar(np.arange(2) + off, x.defer_on_O_mean, width=.31, yerr=x.defer_on_O_std, color=PALETTE[v], label=VNAMES[v],
                   error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 4})
        for r, y, e in zip(b, x.defer_on_O_mean, x.defer_on_O_std):
            ax.annotate(f"{y:.2f}", (r.get_x() + r.get_width() / 2, y + e), xytext=(0, 5), textcoords="offset points", ha="center")
    ax.set_xticks([0, 1], [f"Trained on\n{NAMES[s]}" for s in "AC"]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Deferral rate on set O"); ax.margins(y=.15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=2)
    save(fig, "q3_deferral_on_O")


def disagreements(seed, n=20):
    """Milestone 4: comments where the hard labels of the sources differ, for hand review."""
    c = pd.read_parquet(OUT / "comments.parquet")
    if "q_C" not in c:
        return
    c = c[c.q_B.notna() & c.q_C.notna() & (c.J >= 3)]
    pat = c[["q_A", "q_B", "q_C"]].gt(.5).apply(lambda r: "".join("NY"[int(x)] for x in r), axis=1)
    c = c.assign(pattern=pat)[~pat.isin(["NNN", "YYY"])]
    pick = pd.concat([g.sample(min(len(g), -(-n // c.pattern.nunique())), random_state=seed) for _, g in c.groupby("pattern")]).head(n)
    s = "# Comments where the ground-truth sources disagree\n\nThe pattern gives the crowd (A), LLM (B) and targeted-group (C) labels in that order (Y = hate, N = not hate). Only comments with at least 3 ratings are sampled. Contains offensive language.\n"
    for r in pick.itertuples():
        s += (f"\n## Comment {r.comment_id} (pattern {r.pattern})\n\n> {' '.join(r.text.split())}\n\n- Targeted groups: {', '.join(r.targeted_groups) or 'none'}\n"
              f"- Votes: {r.c_no} no, {r.c_unclear} unclear, {r.c_yes} yes\n- q_A = {r.q_A:.2f}, q_B = {r.q_B:.0f}, q_C = {r.q_C:.0f}\n- Notes: \n")
    (OUT / "disagreements.md").write_text(s)
    print("disagreement patterns (A,B,C):", c.pattern.value_counts().to_dict())


def main():
    args = base_parser(__doc__).parse_args()
    curves(); delta(); group_rates(); q3()
    disagreements(load_config()["seed"] if args.seed is None else args.seed)


if __name__ == "__main__":
    main()
