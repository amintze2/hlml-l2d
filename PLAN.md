# Implementation plan: L2D to a population of hate speech annotators

This file is a handoff for Claude Code. The research design and its rationale are in
`study_plan.pdf` (keep it in the repo root). This file says how to implement it.

**Deadline:** the report is due **December 23, 2026**. Work in the milestone order
below so that a usable result exists at every stage.

---

## 0. Ground rules

- Python 3.10+, runnable both locally and in Google Colab (CPU is enough; a GPU only
  speeds up the embedding step).
- Every script reads settings from `config.yaml` and takes `--seed`. Nothing is
  hardcoded that belongs in the config.
- Every stage writes its output to `outputs/` and skips work that is already done
  (cache by file), so any stage can be re-run without redoing earlier ones.
- **Never use these columns as model inputs:** `hate_speech_score`, `infitms`,
  `outfitms`, `std_err`, `annotator_severity`, `annotator_infitms`,
  `annotator_outfitms`, `hypothesis`, the nine other rating items (`sentiment`,
  `respect`, `insult`, `humiliate`, `status`, `dehumanize`, `violence`, `genocide`,
  `attack_defend`), or any `target_*` column. They are derived from the labels or are
  the annotators' own judgments.
- LLM labels come from the Claude Code CLI (`claude -p`) using Anna's existing login,
  so no API key is needed. Do not use `--bare`, which requires an API key.
- **Stop and ask Anna** at each point marked **CHECKPOINT** below. In particular, never
  start the full LLM labeling run without her explicit go-ahead, because it costs money.

---

## 1. Repo layout

```
hlml-l2d/
  PLAN.md                 # this file
  study_plan.pdf          # research design
  config.yaml
  requirements.txt
  src/
    data.py               # Step 2: load, clean, encode z, targeted groups, in-group
    split.py              # Step 3: two-way annotator x comment split
    crowd_truth.py        # Step 4: pooled model EM + leave-one-out posteriors
    llm_labels.py         # Steps 5-6: prompts, batch requests, caching, parsing
    compare_truths.py     # Step 7: agreement between sources
    embed.py              # Step 8: sentence embeddings
    model.py              # Step 9: L2D network and loss
    train.py              # Step 9: training loop, early stopping, seeds
    evaluate.py           # Step 10: metrics, baselines, group and Q3 analyses
    figures.py            # plots and LaTeX tables for the report
  tests/
    test_crowd_truth.py
    test_model.py
    test_split.py
  outputs/                # all generated files (gitignored)
  run_all.sh              # runs every stage in order
```

`requirements.txt`: `datasets pandas numpy pyarrow scikit-learn torch
sentence-transformers matplotlib pyyaml tqdm`. The `claude` CLI must be installed and
logged in on the machine that runs `llm_labels.py`, which means that step runs on
Anna's computer rather than in Colab.

---

## 2. config.yaml (starting values)

```yaml
seed: 0
seeds: [0, 1, 2, 3, 4]

split:
  annotator_test_frac: 0.30
  comment_test_frac: 0.30
  val_frac: 0.10            # of training annotators and comments
  reference_min_ratings: null   # set after inspecting the ratings-per-comment histogram

crowd:
  smoothing: 1.0            # pseudo-count added to pi
  max_iter: 500
  tol: 1.0e-6

llm:
  backend: claude_cli       # `claude -p` with Anna's Claude login; no API key needed
  model: claude-haiku-5-5   # Haiku, pinned by full name so the labels are reproducible
  comments_per_call: 40     # comments labeled in one `claude -p` call
  samples_per_prompt: 1     # 1 = hard labels; 3 = soft labels (triples the calls)
  max_parallel: 4           # simultaneous `claude -p` processes
  pilot_size: 200
  definition: >-
    TODO: paste the full hate speech definition from Sachdeva et al. (2022), Table 1
    (begins "bias-motivated, hostile and malicious language targeted at a person/group").

embed:
  model: sentence-transformers/all-MiniLM-L6-v2
  batch_size: 256

train:
  hidden: 64
  lr: 1.0e-3
  batch_size: 256
  max_epochs: 50
  patience: 5
```

---

## 3. Data facts (verify, then rely on them)

Load with `datasets.load_dataset("ucberkeley-dlab/measuring-hate-speech")` and take the
`train` split. Use the default config; do **not** pass `'binary'`.

- One row = one annotator's rating of one comment. Expect about 135,556 rows, 39,565
  comments (`comment_id`), and 7,912 annotators (`annotator_id`).
- `hatespeech` is the vote `m`: expected coding **0 = no, 1 = unclear, 2 = yes**.
  Verify by checking that the mean `hate_speech_score` rises across 0, 1, 2 (this is
  the only allowed use of `hate_speech_score`). Stop if it does not.
- Annotator columns: `annotator_age` (numeric, ~105 nulls), `annotator_gender`,
  `annotator_trans`, `annotator_educ`, `annotator_income`, `annotator_ideology`
  (strings), and boolean groups `annotator_race_*`, `annotator_religion_*`,
  `annotator_sexuality_*`. Print `df.filter(like="annotator_").columns` and the unique
  values of each string column before writing encoders; do not assume spellings.
- **Known data bug:** the boolean `annotator_ideology_extremeley_liberal` (misspelled)
  has a single value. Build ideology from the string column `annotator_ideology` only.
- Target columns: `target_<group>` and `target_<group>_<subgroup>` booleans (about 8
  groups and 42 subgroups). These are per-row annotator answers.

---

## 4. Module specifications

### 4.1 `data.py` (Step 2)

Output: `outputs/rows.parquet` (one row per rating) and `outputs/comments.parquet`
(one row per comment), plus `outputs/z_columns.json`.

1. **Votes and counts.** Per comment: `c_no, c_unclear, c_yes`, `J = total`.
2. **Annotator features z** (one row per annotator, ~35 columns):
   - age: standardized using training-set mean/std, missing -> 0 plus `age_missing`.
   - ideology: ordinal extremely_liberal=-3, liberal=-2, slightly_liberal=-1,
     neutral=0, slightly_conservative=1, conservative=2, extremely_conservative=3;
     `no_opinion` -> 0 plus flag `ideology_no_opinion`.
   - education: ordinal 1-8 in increasing order of attainment (confirm the category
     list from the data, then order it).
   - income: ordinal 1-5 in increasing order.
   - gender, trans: one-hot.
   - race, religion, sexuality: copy the boolean columns (multi-hot).
   - Save the final column list to `z_columns.json`.
3. **Targeted groups per comment.** For each `target_*_*` subgroup column, a comment
   targets that subgroup if at least half of its annotators marked it. Store a list of
   readable names (e.g. `target_race_black` -> "Black people") in
   `comments.targeted_groups`. Print the name mapping for Anna to check.
4. **In-group indicator per row.** Build a mapping between target subgroup columns and
   annotator group columns that name the same group (e.g. `target_race_black` <->
   `annotator_race_black`), matching on the shared suffix within race, religion,
   sexuality, and gender. `ingroup = 1` if the annotator belongs to any group the
   comment targets. Print the mapping and the in-group rate.
5. **Reference-set comments.** Print a histogram of ratings per comment. Reference
   comments are the outliers with many ratings. **CHECKPOINT:** show Anna the
   histogram and proposed threshold, then set `split.reference_min_ratings`.
   Flag them as `is_reference`.

### 4.2 `split.py` (Step 3)

Output: a `split` column in `rows.parquet` with values `train`, `val`, `test`, `unused`.

- Exclude reference comments from train/val/test (they stay in the data for Step 7).
- Randomly assign annotators 70/30 and comments 70/30 (seeded).
  `test` = test annotator AND test comment. Within the remaining training annotators
  and comments, assign 10% of each to validation the same way:
  `val` = val annotator AND val comment; `train` = train annotator AND train comment.
  Everything else is `unused`.
- Assert in `tests/test_split.py`: no annotator or comment appears in both train and
  test; no overlap between val and test.
- Print counts of rows, comments, and annotators per split.

### 4.3 `crowd_truth.py` (Step 4, ground truth A)

Pooled model: `t_n ~ Cat(rho)`, `m_{n,j} ~ Cat(pi[t_n])`, `pi` is 2 x 3 (rows: not
hate, hate; columns: no, unclear, yes). Fit on **all** comments (including reference
ones); it uses only votes.

```python
def fit_pooled(C: np.ndarray, smoothing=1.0, max_iter=500, tol=1e-6):
    """C: (N, 3) vote counts. Returns rho (2,), pi (2, 3), q (N, 2)."""
    # init q from soft majority vote: q1 = (c_yes + 0.5) / (c_no + c_yes + 1)
    # loop: M-step  rho = q.mean(0); counts = q.T @ C; pi = (counts + s) / (counts.sum(1, keepdims=True) + 3s)
    #       E-step  logits = log(rho) + C @ log(pi).T ; q = softmax(logits) (log-space)
    #       stop when max |q_new - q| < tol

def loo_posterior(C_n, vote, rho, pi):
    """Posterior for one row with that annotator's own vote removed (no refit)."""
```

Outputs: `comments.q_A` (P(hate)), `rows.q_A_loo` (P(hate) without this row's vote),
and `outputs/crowd_params.json` with `rho` and `pi`.
Test (`tests/test_crowd_truth.py`): simulate votes from a known `rho, pi` and check
EM recovers them within tolerance and that classes are not swapped.

### 4.4 `llm_labels.py` (Steps 5-6, ground truths B and C)

Prompt B (one per comment):

```
You are labeling social media comments for a research study on hate speech.
Definition of hate speech: "{definition}"

Comment: """{text}"""

Does this comment contain hate speech according to the definition above?
Answer with one word: yes or no.
```

Prompt C (only for comments with at least one targeted group): prompt B plus

```
This comment appears to be directed at {targeted_groups}.
Answer the way a member of {targeted_groups}, who has read the
definition above, would answer.
```

Comments without a targeted group copy their B label into C.

Requirements:
- **Calling the CLI.** Run `claude -p` through `subprocess` from an **empty temporary
  directory**, so it does not load this repo's `PLAN.md` or any `CLAUDE.md` as
  context. Pass the prompt on stdin, plus
  `--model <llm.model> --output-format json --json-schema <schema>`. The labeling
  needs no tools.
- **Several comments per call.** Put `comments_per_call` comments in one prompt, each
  with a short integer ID (and, for prompt C, its own targeted group), in shuffled
  order. Ask for one answer per ID. JSON schema:
  `{"type":"object","properties":{"labels":{"type":"array","items":{"type":"object",
  "properties":{"id":{"type":"integer"},"answer":{"type":"string","enum":["yes","no"]}},
  "required":["id","answer"]}}},"required":["labels"]}`.
- **Reading the result.** Check `is_error` first, then read `structured_output.labels`.
  Any ID that is missing or duplicated goes back into a later call (up to two retries),
  then is recorded as missing and counted.
- **Soft label.** The CLI does not return token probabilities. With
  `samples_per_prompt: 1`, use the hard label (q = 1 for yes, 0 for no). With 3, run
  three calls with different shuffles and use the fraction of "yes" answers.
- **Usage limits.** These calls count against Anna's Claude plan limits. Run at most
  `max_parallel` processes. If a call returns `is_error` because of a rate or usage
  limit, pause, then resume from the cache. Log `total_cost_usd` from each response
  (a client-side estimate) for the report.
- **Cache.** Append every parsed answer to `outputs/llm_cache.jsonl` keyed by
  `(comment_id, prompt_type, sample_idx)`; skip keys already present so runs can
  resume after interruption.
- **Usage guard.** Before sending anything, print the number of `claude -p` calls and
  require a `--confirm` flag.
- **Modes:** `--pilot` (random `pilot_size` comments, both prompts) and `--full`.
- Record the model, `comments_per_call`, `samples_per_prompt`, Claude Code version
  (`claude --version`), and run date in `outputs/llm_run_info.json`.
- Note for the report's limitations: labeling several comments in one call can let
  the comments influence each other's answers, which shuffling only partly offsets.

**CHECKPOINT (pilot):** run `--pilot`, then show Anna the parse rate, the yes rate for
B and C, 10 example responses, the average time per call, and the projected number of
calls and hours for `--full`. Wait for her go-ahead.

**CHECKPOINT (full):** run `--full` only after approval. If it is not finished by the
end of December 21, continue the pipeline with the comments labeled so far and log
how many were used.

Outputs: `comments.q_B`, `comments.q_C`.

### 4.5 `compare_truths.py` (Step 7)

- Hard labels: `q > 0.5`. For each pair of A, B, C: percent agreement and Cohen's
  kappa (sklearn).
- LLM sanity check: agreement of B and C with the crowd on reference comments and on
  comments where all annotators voted the same way.
- Count comments where A and C disagree.
- Write `outputs/tables/truth_agreement.csv` and a LaTeX version.

### 4.6 `embed.py` (Step 8)

Embed every comment's `text` once with the configured model (normalized vectors,
384 dims). Save `outputs/embeddings.npy` aligned with `outputs/embedding_ids.npy`
(comment IDs).

### 4.7 `model.py` and `train.py` (Step 9)

```python
class L2DPop(nn.Module):
    # classifier: Linear(384, 2)            -> g0, g1   (sees only e(x))
    # deferral:   Linear(384 + D, 64) -> ReLU -> Linear(64, 1) -> g_perp  (sees [e(x); z])
    def forward(self, e_x, z): return torch.cat([g_cls, g_def], dim=1)  # (B, 3) logits

def l2d_loss(logits, q_hate, w_defer):
    """
    logits: (B, 3) for [not hate, hate, defer]
    q_hate: (B,) soft label P(hate) for the comment
    w_defer: (B,) probability the annotator's vote is correct (0 if vote is unclear)
    loss = -[(1-q) log p0 + q log p1] - w_defer * log p_defer, averaged over the batch
    """
```

Per-row targets for source `s`:

| Source | classifier target `q_hate` | deferral weight `w_defer` |
|---|---|---|
| A (crowd) | `q_A` (full per-comment posterior) | P(truth = vote) using `q_A_loo` |
| B (LLM) | `q_B` | P(truth = vote) using `q_B` |
| C (targeted view) | `q_C` | P(truth = vote) using `q_C` |

with P(truth = vote) = `q` if vote is yes, `1 - q` if vote is no, `0` if unclear.

Variants: `pop` (real z), `popavg` (z = 0), `shuffled` (z rows permuted across
annotators once per seed, so each annotator gets another annotator's features).

Training: Adam, configured lr and batch size, up to `max_epochs`, early stopping on
validation **system accuracy** (Section 4.8) with `patience`. Run every
(source x variant x seed) combination: 3 x 3 x 5 = 45 runs. Save each model's test
predictions (`g0, g1, g_perp` per test row) to `outputs/preds/{source}_{variant}_{seed}.parquet`
so evaluation never retrains.

Test (`tests/test_model.py`): with fixed logits, check the loss matches a hand
computation, and that when `w_defer = 0` the gradient pushes `g_perp` down.

### 4.8 `evaluate.py` (Step 10)

Decision per test row: defer if `g_perp >= max(g0, g1)`, else predict
`argmax(g0, g1)`.

System accuracy against source `s` (expected accuracy under the soft label):
`defer -> w_defer^(s)`, `no defer -> q_hate^(s)` if prediction is hate else
`1 - q_hate^(s)`, averaged over test rows. For A, use the leave-one-out version for
both outcomes.

Report (mean and std over seeds) for every source x variant:
1. System accuracy, deferral rate, and `Delta = acc(pop) - acc(popavg)`.
2. Baselines: classifier only (never defer) and annotator only (always defer).
3. Accuracy vs. deferral-rate curve: add an offset `b` to `g_perp`, sweep `b` over a
   grid, and plot for pop and popavg.
4. **Group analysis (Q1):** deferral rate by annotator race, gender, ideology, and by
   in-group vs. out-of-group rows.
5. **Cross-source evaluation (Q2):** evaluate each source's models against every
   source's labels (3 x 3 table per variant).
6. **Professor's concern (Q3):** the set O of test rows where the annotator's vote
   disagrees with the leave-one-out crowd label (`q_A_loo` rounded) but agrees with
   the C label (`q_C` rounded), ignoring unclear votes. Report |O| and the deferral
   rate on O for models trained on A vs. trained on C, for pop and popavg.

Write `outputs/tables/*.csv` and LaTeX versions, and `outputs/results.json`.

### 4.9 `figures.py`

PDF figures at report quality (matplotlib, readable fonts, labeled axes):
1. Accuracy vs. deferral rate curves (one panel per source).
2. Bar chart of `Delta` by source with error bars over seeds.
3. Deferral rate by annotator group (pop vs. popavg), for sources A and C.
4. Deferral rate on set O (Q3), A-trained vs. C-trained.

---

## 5. Milestones (work in this order)

1. **Milestone 1 (required):** Sections 4.1-4.3, 4.6-4.8 with source A only, all
   three variants. Gives a complete Q1 result even if the LLM work fails.
2. **Milestone 2 (required):** LLM pilot, then the full run for B and C (Section 4.4),
   Section 4.5, and training/evaluation for B and C.
3. **Milestone 3 (strongly recommended):** Q3 analysis and all figures.
4. **Milestone 4 (optional):** pull about 20 comments where the sources disagree into
   `outputs/disagreements.md` (comment text, votes, q_A, q_B, q_C) for Anna to review
   by hand.

After each milestone, print a short summary of what ran, the key numbers, and anything
that looked wrong.

---

## 6. Sanity checks to run automatically

- Split disjointness asserts pass.
- `hatespeech` coding check passes (Section 3).
- Every L2D model beats or matches the better of the two baselines on its own source;
  print a warning if not.
- `shuffled` should not beat `pop` by more than noise; print both side by side.
- Report how many LLM answers were unparseable or missing.
