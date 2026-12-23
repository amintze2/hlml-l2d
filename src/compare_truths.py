"""Step 7: agreement between the sources of ground truth."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUT, base_parser


def main():
    base_parser(__doc__).parse_args()
    c = pd.read_parquet(OUT / "comments.parquet")
    hard = {s: c[f"q_{s}"] > 0.5 for s in "ABC"}
    votes = c[["c_no", "c_unclear", "c_yes"]]
    subsets = {"all": np.ones(len(c), bool), "reference": c["is_reference"].values,
               "unanimous (J>=2)": ((votes.max(axis=1) == c["J"]) & (c["J"] >= 2) & (c["c_unclear"] == 0)).values}
    out = []
    for name, m in subsets.items():
        for a, b in combinations("ABC", 2):
            k = m & c[f"q_{a}"].notna().values & c[f"q_{b}"].notna().values
            if not k.any():  # labels are still partial
                continue
            x, y = hard[a][k], hard[b][k]
            out.append({"comments": name, "pair": f"{a}-{b}", "n": int(k.sum()),
                        "agreement": (x == y).mean(), "kappa": cohen_kappa_score(x, y), "disagree": int((x != y).sum())})
    t = pd.DataFrame(out)
    (OUT / "tables").mkdir(exist_ok=True)
    t.to_csv(OUT / "tables/truth_agreement.csv", index=False)
    t.to_latex(OUT / "tables/truth_agreement.tex", index=False, float_format="%.3f")
    print(t.round(3).to_string(index=False))
    print("yes rate:", {s: round(float(hard[s][c[f'q_{s}'].notna()].mean()), 3) for s in "ABC"})


if __name__ == "__main__":
    main()
