"""Step 2: load, clean, encode annotators, targeted groups, in-group indicator."""
import json

import datasets
import pandas as pd

from common import OUT, base_parser, digest, is_done, load_config, mark_done, write_parquet

VERSION = 2  # bump when the encoding below changes

IDEOLOGY = {"extremely_liberal": -3, "liberal": -2, "slightly_liberal": -1, "neutral": 0,
            "slightly_conservative": 1, "conservative": 2, "extremely_conservative": 3,
            "no_opinion": 0}
EDUCATION = ["some_high_school", "high_school_grad", "some_college", "college_grad_aa",
             "college_grad_ba", "masters", "professional_degree", "phd"]
INCOME = ["<10k", "10k-50k", "50k-100k", "100k-200k", ">200k"]

NAMES = {
    "race_asian": "Asian people", "race_black": "Black people", "race_latinx": "Latinx people",
    "race_middle_eastern": "Middle Eastern people", "race_native_american": "Native American people",
    "race_pacific_islander": "Pacific Islander people", "race_white": "white people",
    "race_other": "people of another racial or ethnic group",
    "religion_atheist": "atheists", "religion_buddhist": "Buddhists",
    "religion_christian": "Christians", "religion_hindu": "Hindus", "religion_jewish": "Jewish people",
    "religion_mormon": "Mormons", "religion_muslim": "Muslims",
    "religion_other": "people of another religion",
    "origin_immigrant": "immigrants", "origin_migrant_worker": "migrant workers",
    "origin_specific_country": "people from a specific country",
    "origin_undocumented": "undocumented immigrants", "origin_other": "people of another national origin",
    "gender_men": "men", "gender_non_binary": "non-binary people",
    "gender_transgender_men": "transgender men", "gender_transgender_unspecified": "transgender people",
    "gender_transgender_women": "transgender women", "gender_women": "women",
    "gender_other": "people of another gender",
    "sexuality_bisexual": "bisexual people", "sexuality_gay": "gay people",
    "sexuality_lesbian": "lesbians", "sexuality_straight": "straight people",
    "sexuality_other": "people of another sexual orientation",
    "age_children": "children", "age_teenagers": "teenagers", "age_young_adults": "young adults",
    "age_middle_aged": "middle-aged people", "age_seniors": "seniors",
    "age_other": "people of another age group",
    "disability_physical": "people with physical disabilities",
    "disability_cognitive": "people with cognitive disabilities",
    "disability_neurological": "people with neurological disabilities",
    "disability_visually_impaired": "visually impaired people",
    "disability_hearing_impaired": "hearing impaired people",
    "disability_unspecific": "people with disabilities",
    "disability_other": "people with another disability",
    "politics_alt_right": "alt-right people", "politics_communist": "communists",
    "politics_conservative": "conservatives", "politics_democrat": "Democrats",
    "politics_green_party": "Green Party supporters", "politics_leftist": "leftists",
    "politics_liberal": "liberals", "politics_libertarian": "libertarians",
    "politics_republican": "Republicans", "politics_socialist": "socialists",
    "politics_other": "people with another political affiliation",
}


def ingroup_map(columns):
    """target subgroup column -> annotator column naming the same group.

    "Other" is left out: sharing an "other" box does not mean sharing a group.
    """
    m = {}
    for s in NAMES:  # subgroups only, not parent columns such as target_gender
        t = f"target_{s}"
        if s.endswith("_other") or s.split("_")[0] not in ("race", "religion", "sexuality", "gender"):
            continue
        a = {"sexuality_lesbian": "annotator_sexuality_gay"}.get(s, f"annotator_{s}")
        if s.startswith("gender_transgender"):
            a = "annotator_transgender"
        if a in columns:
            m[t] = a
    return m


def check_vote_coding(df):
    """The only allowed use of hate_speech_score."""
    means = df.groupby("hatespeech")["hate_speech_score"].mean()
    if list(means.index) != [0, 1, 2] or not means.is_monotonic_increasing:
        raise SystemExit(f"STOP: unexpected hatespeech coding:\n{means}")
    print("hatespeech coding check passed:", means.round(2).to_dict())


def encode_annotators(df):
    """One row per annotator. Age, education and income stay raw here; split.py fills
    their missing values and standardizes age using training annotators only."""
    a = df.drop_duplicates("annotator_id").set_index("annotator_id")
    for col, known in [("annotator_ideology", IDEOLOGY), ("annotator_educ", EDUCATION),
                       ("annotator_income", INCOME)]:
        unknown = set(a[col].dropna()) - set(known)
        assert not unknown, f"unexpected values in {col}: {unknown}"
    z = pd.DataFrame(index=a.index)
    z["age"] = a["annotator_age"].astype(float)
    z["age_missing"] = a["annotator_age"].isna().astype(float)
    z["ideology"] = a["annotator_ideology"].map(IDEOLOGY)
    z["ideology_no_opinion"] = (a["annotator_ideology"] == "no_opinion").astype(float)
    z["education"] = a["annotator_educ"].map({v: i + 1 for i, v in enumerate(EDUCATION)})
    z["income"] = a["annotator_income"].map({v: i + 1 for i, v in enumerate(INCOME)})
    for col, name in [("annotator_gender", "gender"), ("annotator_trans", "trans")]:
        for v in sorted(a[col].dropna().unique()):
            z[f"{name}_{v}"] = (a[col] == v).astype(float)
    for c in a.columns:
        if c.startswith(("annotator_race_", "annotator_religion_", "annotator_sexuality_")):
            z[c.removeprefix("annotator_")] = a[c].astype(float)
    return z


def main():
    args = base_parser(__doc__).parse_args()
    load_config()
    key = digest(VERSION, NAMES, EDUCATION, INCOME, IDEOLOGY)
    files = [OUT / f for f in ("rows.parquet", "comments.parquet", "annotators_raw.parquet", "z_columns.json")]
    if not args.force and is_done("data", key, *files):
        print("data: cached"); return
    df = datasets.load_dataset("ucberkeley-dlab/measuring-hate-speech")["train"].to_pandas()
    print(f"{len(df)} rows, {df.comment_id.nunique()} comments, {df.annotator_id.nunique()} annotators")
    check_vote_coding(df)
    assert not df.duplicated(["comment_id", "annotator_id"]).any()

    votes = pd.crosstab(df["comment_id"], df["hatespeech"].astype(int))
    votes.columns = ["c_no", "c_unclear", "c_yes"]
    comments = df.groupby("comment_id")[["text"]].first().join(votes)
    comments["J"] = votes.sum(axis=1)

    z = encode_annotators(df)
    (OUT / "z_columns.json").write_text(json.dumps(list(z.columns), indent=1))
    print(f"z has {z.shape[1]} columns")

    targets = [f"target_{s}" for s in NAMES]
    expected = {c for c in df.columns if c.startswith("target_") and c.count("_") >= 2}
    assert set(targets) == expected, set(targets) ^ expected
    marked = df.groupby("comment_id")[targets].mean() >= 0.5
    readable = [NAMES[t.removeprefix("target_")] for t in targets]
    comments["targeted_groups"] = [[n for n, on in zip(readable, r) if on] for r in marked.values]
    print("\nTarget name mapping (comments targeting each):")
    for t, n in zip(targets, readable):
        print(f"  {t:42s} -> {n:45s} {marked[t].sum():6d}")
    print("comments with a targeted group:", (comments["targeted_groups"].str.len() > 0).sum())

    imap = ingroup_map(df.columns)
    print("\nIn-group mapping:"); [print(f"  {t:42s} <-> {a}") for t, a in imap.items()]
    row_marked = marked.loc[df["comment_id"]]
    ingroup = sum((row_marked[t].values & df[a].values.astype(bool)).astype(int) for t, a in imap.items()) > 0
    mappable = row_marked[list(imap)].any(axis=1).values

    rows = df[["comment_id", "annotator_id"]].copy()
    rows["vote"] = df["hatespeech"].astype(int)
    rows["ingroup"] = ingroup.astype(int)
    rows["target_mappable"] = mappable.astype(int)  # a target the annotator could belong to
    for c in ["annotator_gender", "annotator_ideology"]:
        rows[c] = df[c]
    for c in df.columns:
        if c.startswith("annotator_race_"):
            rows[c] = df[c].astype(bool)
    print(f"in-group rate: {ingroup.mean():.3f} of all rows, {ingroup[mappable].mean():.3f} of rows with a mappable target")

    print("\nRatings per comment:")
    bins = pd.cut(comments["J"], [0, 1, 2, 3, 4, 5, 6, 100, 200, 300, 400, 500, 600, 700, 800, 900])
    print(bins.value_counts().sort_index().to_string())

    write_parquet(rows, files[0])
    write_parquet(comments.reset_index(), files[1])
    write_parquet(z.reset_index(), files[2])
    mark_done("data", key)


if __name__ == "__main__":
    main()
