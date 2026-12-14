"""Score run files on every metric and print one row per run.

    uv run src/evaluate.py [RUN.json ...] [--data DIR] [--no-judge] [--judge-model M] [--force] [--all]

Without RUN.json, the runs are every *.json under input/logs/ (the run files of the methods), at any depth,
except in hidden folders (superseded runs, such as .stale-dataset/);
a JSON file that is not a run file (no method, dataset, budget and queries) is skipped and named on the console.
A run that already has a result in results/ for the same run content, the same gold of its questions, the same
judge (or no judge) and the same scoring rules (SCORING) is not evaluated again; --force evaluates it again. The table shows the runs evaluated in this
pass; --all adds the stored results of the others.

Metrics, as means over the questions of the dataset:
  retrieval   hit, answer_recall, answer_recall_multi (questions with two or more answer nodes), precision and
              f1 of the retrieved nodes against the answer nodes, chain_hit (complete-chain hit: the retrieved edges
              join some answer node to every query entity node, in either direction)
  generation  llm_hit (accuracy), llm_f1 (LLM judge); str_hit, str_f1 (string match)
  cost        tokens of the context, over_budget (share of contexts above the budget; none for a run without
              a budget), empty (share of empty contexts), retrieval_time_s (mean over all questions, empty
              contexts included); the .jsonl also keeps the parts of the retrieval time that a run file of
              c-graph-rag gives (TIMERS), for the beam figure of the paper (src/paper.py)
  selection   objective (mean over the questions whose run entry has one), optimal and feasible (share of the
              questions with that solver status; none for a run where no question has either), and the count
              of each status in "statuses"
In the C-Graph-RAG paper (Sec. 5.1), correctness is llm_hit, complete-chain hit is chain_hit, and the context tokens
and retrieval time are tokens and retrieval_time_s.
The table shows the metrics of SHOWN; the results files hold all of them.
A predicted answer that names an unnamed node only by its placeholder of the context ("#1", "Florida vacationers #2";
metrics.split_placeholders) counts as a wrong answer for the judge and the string scores, and the judge never sees it.

The gold is read from DIR/<dataset>/questions.jsonl; DIR defaults to $CGRAG_DATA (set in .env).
For each run, results/<method>__<dataset>__B<budget>__<generator>__<time>__<run hash>.json (Bnone for a run without
a budget) holds the means,
overall and by number of facts (and by question type where the dataset has one), and the .jsonl next to it
the scores of each question; <time> is when the evaluation started.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from prettytable import PrettyTable

import metrics
from judge import DEFAULT_MODEL, Judge
from run_format import load_gold, load_names, load_run, run_hash

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["hit", "chain_hit", "answer_recall", "answer_recall_multi", "precision", "f1", "llm_hit", "llm_f1", "str_hit", "str_f1",
           "tokens", "over_budget", "empty", "retrieval_time_s", "objective", "optimal", "feasible"]
SHOWN = ["hit", "chain_hit", "answer_recall_multi", "llm_hit", "tokens", "retrieval_time_s", "objective", "optimal", "feasible"]
TIMERS = ["growth_time_s", "scoring_time_s", "greedy_time_s", "solve_time_s"]   # beam search (scoring included),
#                scoring, greedy warm-start, selection (warm-start included)
SCORING = 4   # version of the scoring rules; 2: placeholder answers are wrong answers; 3: precision, f1, objective, status;
#                4: chain_hit


def judged_prediction(q, names):
    """The prediction the judge reads, without its placeholder answers, and the number of those."""
    kept, dropped = metrics.split_placeholders(q, names)
    return (q["prediction"] if not dropped else "\n".join(f"ans: {a}" for a in kept)), dropped


def score_run(run, gold, names, count_tokens, judge):
    """Per-question scores, and where the judge's verdicts are (None without a judge)."""
    rows = []
    for q in run["queries"]:
        g = gold[q["id"]]
        row = {"id": q["id"], "facts": g.get("facts"), "type": g.get("type"), "n_answers": len(set(g["a_nodes"])),
               "status": q.get("status"), "objective": q.get("objective")}
        row |= metrics.retrieval(q, g) | metrics.chain_hit(q, g) | metrics.string_scores(q, g, names) | metrics.cost(q, run["budget"], count_tokens)
        row |= {k: q[k] for k in TIMERS if isinstance(q.get(k), (int, float))}
        rows.append(row)
    if judge is None:
        return rows, None
    items = [(q["id"], gold[q["id"]]["question"], gold[q["id"]]["answers"], *judged_prediction(q, names))
             for q in run["queries"]]
    scores, info = judge.score_all(run_hash(run), items)
    for row, s in zip(rows, scores):
        row |= s
    return rows, info


def relative(path):
    """A path inside the repository relative to it, so that the results hold no local paths."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def means(rows):
    out = {"questions": len(rows)}
    solved = any(r.get("status") in ("optimal", "feasible") for r in rows)
    for c in COLUMNS:
        if c == "answer_recall_multi":
            vals = [r["answer_recall"] for r in rows if r["n_answers"] > 1]
        elif c in ("optimal", "feasible"):
            vals = [float(r.get("status") == c) for r in rows] if solved else []
        else:
            vals = [r[c] for r in rows if r.get(c) is not None]
        out[c] = statistics.fmean(vals) if vals else None
    out["statuses"] = dict(Counter(r.get("status") for r in rows if r.get("status") is not None))
    return out


def summary(run, rows):
    s = {k: run[k] for k in ("method", "dataset", "budget", "generator")} | {"all": means(rows)}
    for field in ("facts", "type"):
        groups = defaultdict(list)
        for r in rows:
            if r[field] is not None:
                groups[r[field]].append(r)
        if groups:
            s[f"by_{field}"] = {str(k): means(v) for k, v in sorted(groups.items())}
    return s


def run_name(s):
    """The method and the name of its run file, without the budget and generator parts."""
    drop = {f"B{s['budget']}", "Bnone", re.sub(r"[^A-Za-z0-9._-]+", "-", s["generator"])}
    stem = "__".join(part for part in Path(s["run_file"]).stem.split("__") if part not in drop)
    return s["method"] if stem == s["method"] else f"{s['method']} {stem}"


def table(summaries):
    """The console table: the mean tokens of the context as a percentage of the budget ("98.2% of 250"), or as
    tokens for a run without a budget ("1834.2 tokens"), without over_budget."""
    shown = ["% budget" if c == "tokens" else c for c in SHOWN]
    t = PrettyTable(["run", "dataset"] + shown)
    t.align = "r"
    t.align["run"] = t.align["dataset"] = "l"
    for s in summaries:
        a = s["all"]
        cells = []
        for c in SHOWN:
            if a.get(c) is None:
                cells.append("-")
            elif c == "tokens" and s["budget"] is None:
                cells.append(f"{a[c]:.1f} tokens")
            elif c == "tokens":
                cells.append(f"{100 * a[c] / s['budget']:.1f}% of {s['budget']}")
            else:
                cells.append(f"{a[c]:.3f}")
        t.add_row([run_name(s), s["dataset"]] + cells)
    return t.get_string()


def gold_hash(run, gold):
    """Hash of the gold of the run's questions, in the run's order."""
    data = json.dumps([gold[q["id"]] for q in run["queries"]], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def evaluated(out):
    """The latest stored summary of each (run hash, gold hash, judge, tokenizer) in the results folder, scored with
    the current rules (SCORING)."""
    done = {}
    for path in sorted(out.glob("*.json")):
        s = json.loads(path.read_text())
        if s.get("scoring") != SCORING:
            continue
        key = (s.get("run_hash"), s.get("gold_hash"), s.get("judge"), s.get("tokenizer"))
        if None not in key[:2] and (key not in done or s["evaluated_at"] >= done[key]["evaluated_at"]):
            done[key] = s
    return done


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run files (default: every *.json under input/logs/)")
    p.add_argument("--data", type=Path, default=os.environ.get("CGRAG_DATA"))
    p.add_argument("--no-judge", action="store_true", help="skip the LLM judge (no API calls)")
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", DEFAULT_MODEL))
    p.add_argument("--tokenizer", default="o200k_base", help="tiktoken encoding used to count context tokens")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--force", action="store_true", help="evaluate runs that already have a result again")
    p.add_argument("--all", action="store_true", help="also show the stored results of runs not evaluated now")
    args = p.parse_args()
    if args.data is None:
        p.error("no data directory: pass --data or set CGRAG_DATA in .env")

    enc = tiktoken.get_encoding(args.tokenizer)
    count_tokens = lambda text: len(enc.encode(text, disallowed_special=()))
    logs = ROOT / "input" / "logs"
    runs = args.runs or sorted(f for f in logs.rglob("*.json")
                               if not any(x.startswith(".") for x in f.relative_to(logs).parts))
    if not runs:
        p.error("no run files given and none under input/logs/")
    args.out.mkdir(parents=True, exist_ok=True)
    done = {} if args.force else evaluated(args.out)
    judge_model = None if args.no_judge else args.judge_model
    judge = None
    started = datetime.now().strftime("%Y%m%d-%H%M%S")
    summaries, stored, names = [], [], {}
    skipped = []
    for i, path in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {path.name}", file=sys.stderr, flush=True)
        head = json.loads(path.read_text())
        if not (isinstance(head, dict) and all(k in head for k in ("method", "dataset", "budget", "queries"))):
            skipped.append(path)
            continue
        gold = load_gold(args.data, head["dataset"])
        run = load_run(path, gold)
        h, gh = run_hash(run), gold_hash(run, gold)
        if (h, gh, judge_model, args.tokenizer) in done:
            stored.append(done[(h, gh, judge_model, args.tokenizer)])
            print("  already evaluated", file=sys.stderr, flush=True)
            continue
        if judge is None and judge_model is not None:
            judge = Judge(judge_model)
        if head["dataset"] not in names:
            names[head["dataset"]] = load_names(args.data, head["dataset"])
        rows, judged = score_run(run, gold, names[head["dataset"]], count_tokens, judge)
        if judged is not None:
            judged["verdicts"] = relative(judged["verdicts"])
        s = summary(run, rows) | {"run_file": relative(path), "run_hash": h, "gold_hash": gh, "evaluated_at": started,
                                  "judge": None if judge is None else judge.model, "judge_verdicts": judged,
                                  "tokenizer": args.tokenizer, "scoring": SCORING}
        parts = [run["method"], run["dataset"], f"B{run['budget']}".replace("None", "none"), run["generator"],
                 started, h[:8]]
        if args.tokenizer != "o200k_base":   # kept apart from the result of the same run with the default tokenizer
            parts.append(args.tokenizer)
        stem = "__".join(re.sub(r"[^A-Za-z0-9._-]+", "-", str(x)) for x in parts)
        (args.out / f"{stem}.json").write_text(json.dumps(s, indent=2) + "\n")
        with open(args.out / f"{stem}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summaries.append(s)
    for path in skipped:
        print(f"skipped {path}: not a run file")
    print(f"{len(summaries)} evaluated, {len(stored)} already evaluated (--all to show them, --force to redo)")
    shown = summaries + stored if args.all else summaries
    if shown:
        print(table(shown))


if __name__ == "__main__":
    main()
