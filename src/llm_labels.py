"""Steps 5-6: LLM labels for ground truths B and C through `claude -p`.

  --pilot      label `pilot_size` random comments with both prompts
  --full       label every comment (needs Anna's explicit go-ahead)
  --finalize   only copy cached answers into comments.q_B / comments.q_C
Nothing is sent without --confirm.
"""
import datetime
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import OUT, base_parser, digest, load_config, write_parquet

CACHE, CALLS = OUT / "llm_cache.jsonl", OUT / "llm_calls.jsonl"
MAX_RETRIES, TIMEOUT_S = 2, 300
LIMIT_WAIT_S, MAX_LIMIT_WAITS = 600, 30
SYSTEM = "You are a careful annotator for a research study. Return one label for every comment ID."
SCHEMA = {"type": "object", "properties": {"labels": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"},
                                     "answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["id", "answer"]}}}, "required": ["labels"]}
HEADER = '''You are labeling social media comments for a research study on hate speech.
Definition of hate speech: "{definition}"

Below are {n} comments, each with an ID. Judge each comment on its own, independently of the others.
'''
ITEM = '''
ID {i}
Comment: """{text}"""
'''
TARGET = '''This comment appears to be directed at {g}.
Answer the way a member of {g}, who has read the definition above, would answer.
'''
FOOTER = '''
For each ID: does this comment contain hate speech according to the definition above?
Answer yes or no, with exactly one answer for every ID from 1 to {n}.
'''
_lock = threading.Lock()


class LimitReached(Exception):
    pass


def join_groups(g):
    g = list(g)
    return g[0] if len(g) == 1 else ", ".join(g[:-1]) + " and " + g[-1]


def build_prompt(ptype, items, definition):
    """items: list of (text, targeted_groups); IDs are 1..n in the given order."""
    s = HEADER.format(definition=definition, n=len(items))
    for i, (text, groups) in enumerate(items, 1):
        s += ITEM.format(i=i, text=text)
        if ptype == "C":
            s += TARGET.format(g=join_groups(groups))
    return s + FOOTER.format(n=len(items))


def parse_labels(labels, n):
    """{id: answer} for IDs that appear exactly once and are in range."""
    ids = [l["id"] for l in labels]
    return {l["id"]: l["answer"] for l in labels if ids.count(l["id"]) == 1 and 1 <= l["id"] <= n}


def settings_key(cfg):
    """Cached answers count only if model and prompts are unchanged."""
    return digest(cfg["model"], cfg["definition"], cfg["comments_per_call"], SYSTEM, HEADER, ITEM, TARGET, FOOTER)


def append(path, records):
    with _lock, open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def call_cli(prompt, model):
    # Safe mode, no tools and an empty directory: no CLAUDE.md, plugins or MCP servers
    # reach the model, so every call sees only the prompt.
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
           "--system-prompt", SYSTEM, "--tools", "", "--safe-mode", "--strict-mcp-config",
           "--no-session-persistence"]
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=d, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"is_error": True, "result": "timeout", "seconds": time.time() - t0}
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        out = {"is_error": True, "result": (r.stdout + r.stderr)[-500:]}
    out["seconds"] = time.time() - t0
    return out


def run_call(batch, ptype, sample, cfg, skey):
    """Label one batch of (comment_id, text, groups); returns IDs left without an answer."""
    for _ in range(MAX_LIMIT_WAITS):
        out = call_cli(build_prompt(ptype, [(t, g) for _, t, g in batch], cfg["definition"]), cfg["model"])
        msg = str(out.get("result", ""))
        limited = bool(out.get("is_error")) and any(w in msg.lower() for w in ("limit", "429", "overloaded", "529"))
        labels = {}
        if not out.get("is_error"):
            labels = parse_labels((out.get("structured_output") or {}).get("labels", []), len(batch))
        append(CALLS, [{"time": datetime.datetime.now().isoformat(timespec="seconds"), "type": ptype,
                        "sample": sample, "sent": len(batch), "parsed": len(labels), "settings": skey,
                        "is_error": bool(out.get("is_error")), "error": msg[:300] if out.get("is_error") else None,
                        "seconds": round(out["seconds"], 1), "cost_usd": out.get("total_cost_usd"),
                        "models": list((out.get("modelUsage") or {}).keys())}])
        if not limited:
            append(CACHE, [{"comment_id": int(batch[i - 1][0]), "type": ptype, "sample": sample,
                            "answer": a, "settings": skey} for i, a in labels.items()])
            return [b for i, b in enumerate(batch, 1) if i not in labels]
        print(f"limit hit, waiting {LIMIT_WAIT_S}s: {msg[:150]}", flush=True)
        time.sleep(LIMIT_WAIT_S)
    raise LimitReached(msg)


def make_batches(todo, size, rng):
    return [[todo[i] for i in idx] for idx in np.array_split(rng.permutation(len(todo)), -(-len(todo) // size))] if todo else []


def pending(comments, ptype, sample, have):
    """Comments still needing an answer; C is asked only when a group is targeted."""
    return [(r.comment_id, r.text, r.targeted_groups) for r in comments.itertuples()
            if (r.comment_id, ptype, sample) not in have and (ptype == "B" or len(r.targeted_groups))]


def finalize(comments, skey):
    recs = pd.DataFrame([r for r in read_jsonl(CACHE) if r["settings"] == skey])
    comments = comments.drop(columns=["q_B", "q_C"], errors="ignore")
    for t in "BC":
        q = {}
        if len(recs):
            r = recs[recs["type"] == t].drop_duplicates(["comment_id", "sample"])
            q = (r["answer"] == "yes").groupby(r["comment_id"]).mean()
        comments[f"q_{t}"] = comments["comment_id"].map(q).astype(float)
    untargeted = comments["targeted_groups"].str.len() == 0
    comments.loc[untargeted, "q_C"] = comments.loc[untargeted, "q_B"]
    write_parquet(comments, OUT / "comments.parquet")
    print("labeled comments:", {t: int(comments[f"q_{t}"].notna().sum()) for t in "BC"}, "of", len(comments))
    return comments


def main():
    p = base_parser(__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for m in ("pilot", "full", "finalize"):
        mode.add_argument(f"--{m}", action="store_true")
    p.add_argument("--confirm", action="store_true", help="actually send the calls")
    args = p.parse_args()
    conf = load_config(); cfg = conf["llm"]
    seed = conf["seed"] if args.seed is None else args.seed
    comments = pd.read_parquet(OUT / "comments.parquet")
    skey = settings_key(cfg)
    if args.finalize:
        finalize(comments, skey); return

    todo_set = comments.sample(cfg["pilot_size"], random_state=seed) if args.pilot else comments
    rng = np.random.default_rng(seed)
    have = {(r["comment_id"], r["type"], r["sample"]) for r in read_jsonl(CACHE) if r["settings"] == skey}
    jobs = [(b, t, s) for s in range(cfg["samples_per_prompt"]) for t in "BC"
            for b in make_batches(pending(todo_set, t, s, have), cfg["comments_per_call"], rng)]
    print(f"{len(jobs)} `claude -p` calls to send ({sum(len(j[0]) for j in jobs)} labels), model {cfg['model']}", flush=True)
    if not args.confirm:
        print("Dry run. Add --confirm to send."); return

    (OUT / "llm_run_info.json").write_text(json.dumps({
        "model": cfg["model"], "comments_per_call": cfg["comments_per_call"],
        "samples_per_prompt": cfg["samples_per_prompt"], "definition": cfg["definition"], "system_prompt": SYSTEM,
        "claude_code_version": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip(),
        "run_date": datetime.date.today().isoformat(), "mode": "pilot" if args.pilot else "full"}, indent=1))
    t0 = time.time()
    for attempt in range(1 + MAX_RETRIES):
        with ThreadPoolExecutor(cfg["max_parallel"]) as ex:
            left = list(ex.map(lambda j: run_call(j[0], j[1], j[2], cfg, skey), jobs))
        retry = {}
        for (_, t, s), miss in zip(jobs, left):
            retry.setdefault((t, s), []).extend(miss)
        jobs = [(b, t, s) for (t, s), m in retry.items() for b in make_batches(m, cfg["comments_per_call"], rng)]
        print(f"pass {attempt + 1}: {sum(map(len, left))} answers missing, {time.time() - t0:.0f}s elapsed", flush=True)
        if not jobs:
            break
    missing = [{"comment_id": int(b[0]), "type": t, "sample": s} for batch, t, s in jobs for b in batch]
    (OUT / "llm_missing.json").write_text(json.dumps(missing))
    print("missing after retries:", len(missing))
    finalize(pd.read_parquet(OUT / "comments.parquet"), skey)


if __name__ == "__main__":
    main()
