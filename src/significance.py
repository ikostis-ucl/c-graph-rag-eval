"""Paired significance tests between runs that evaluate.py has scored, question by question.

    uv run src/significance.py A.json B.json [A.json B.json ...] [--metrics llm_hit hit answer_recall_multi]
        [--resamples 10000] [--seed 0] [--out PATH] [--results DIR]

The run files come in pairs (A, B); each pair is tested on the difference B - A. A run's per-question scores are
those of its latest result in results/ (evaluate.py, the current scoring rules, with a judge) for the same run
content; a run without one is an error, so evaluate.py runs first. The two runs of a pair must hold the same
questions of the same dataset; their scores are joined by question id.

Per pair and metric, over the questions the metric covers (answer_recall_multi: the questions with two or more
answer nodes, as in evaluate.py):
  A, B          the means, as evaluate.py gives them
  diff          B - A
  95% CI        of the mean difference, by the paired bootstrap (percentiles of --resamples resamples)
  p             two-sided: for a 0/1 metric (hit, llm_hit), the exact McNemar test, from the questions where the two
                runs differ (b: A right and B wrong, c: the reverse; p = P(X <= min(b, c)) * 2 under X ~ Bin(b + c,
                1/2), at most 1); for any other metric, the paired permutation test (signs of the differences
                flipped at random, --resamples times; p = (count of |mean| >= |observed mean| + 1) / (resamples + 1))
  p (Holm)      p adjusted by Holm's method over the pairs of the call, per metric
  b / c         for a 0/1 metric, the discordant counts above
The resamples are drawn with --seed, so a call gives the same intervals and p-values each time.
--out writes the rows as JSON.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

from prettytable import PrettyTable

from evaluate import ROOT, SCORING
from run_format import run_hash

BINARY = {"hit", "llm_hit", "str_hit"}
DEFAULT_METRICS = ["llm_hit", "hit", "answer_recall_multi"]


def scores_of(path, results):
    """(summary, per-question rows by id) of the latest judged result of the run file `path` in `results`, with tokens
    counted by o200k_base (the default of evaluate.py)."""
    h = run_hash(json.loads(Path(path).read_text()))
    found = []
    for f in results.glob("*.json"):
        s = json.loads(f.read_text())
        if (s.get("run_hash") == h and s.get("judge") is not None and s.get("scoring") == SCORING
                and s.get("tokenizer") == "o200k_base"):
            found.append((s["evaluated_at"], f, s))
    if not found:
        sys.exit(f"{path}: no judged result in {results}; run evaluate.py on it first")
    _, f, s = max(found, key=lambda x: x[0])
    with open(f.with_suffix(".jsonl")) as g:
        rows = {r["id"]: r for r in map(json.loads, g)}
    return s, rows


def values(rows, ids, metric):
    """The per-question values of `metric`, over the questions it covers."""
    if metric == "answer_recall_multi":
        return [rows[i]["answer_recall"] for i in ids if rows[i]["n_answers"] > 1]
    return [rows[i][metric] for i in ids]


def mcnemar(a, b):
    """(p, b, c) of the exact two-sided McNemar test on paired 0/1 values a and b."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n
    return min(1.0, 2 * tail), n10, n01


def permutation(d, resamples, rng):
    """Two-sided p of the paired permutation test on the differences d."""
    observed = abs(sum(d))
    hits = sum(1 for _ in range(resamples) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= observed - 1e-12)
    return (hits + 1) / (resamples + 1)


def bootstrap(d, resamples, rng):
    """95% percentile interval of the mean of d over paired bootstrap resamples."""
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]


def holm(ps):
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def label(s):
    return f"{Path(s['run_file']).stem.split('__cross__')[0]} B{s['budget']}" if s.get("run_file") else s["method"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run files, in pairs A B")
    p.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if len(args.runs) % 2:
        p.error("run files come in pairs: A B [A B ...]")

    out = []
    for a_path, b_path in zip(args.runs[::2], args.runs[1::2]):
        (sa, ra), (sb, rb) = scores_of(a_path, args.results), scores_of(b_path, args.results)
        if sa["dataset"] != sb["dataset"] or set(ra) != set(rb):
            sys.exit(f"{a_path} and {b_path}: not the same questions of the same dataset")
        ids = sorted(ra)
        for metric in args.metrics:
            rng = random.Random(f"{args.seed}|{a_path.name}|{b_path.name}|{metric}")
            va, vb = values(ra, ids, metric), values(rb, ids, metric)
            d = [y - x for x, y in zip(va, vb)]
            row = {"dataset": sa["dataset"], "A": label(sa), "B": label(sb), "metric": metric, "n": len(d),
                   "mean_A": sum(va) / len(va), "mean_B": sum(vb) / len(vb), "diff": sum(d) / len(d)}
            row["ci_low"], row["ci_high"] = bootstrap(d, args.resamples, rng)
            if metric in BINARY:
                row["p"], row["b"], row["c"] = mcnemar(va, vb)
            else:
                row["p"], row["b"], row["c"] = permutation(d, args.resamples, rng), None, None
            out.append(row)
    for metric in args.metrics:
        rows = [r for r in out if r["metric"] == metric]
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = q

    t = PrettyTable(["dataset", "A", "B", "metric", "n", "A mean", "B mean", "diff", "95% CI", "p", "p (Holm)",
                     "b / c"])
    t.align = "r"
    for r in out:
        t.add_row([r["dataset"], r["A"], r["B"], r["metric"], r["n"], f"{100 * r['mean_A']:.1f}",
                   f"{100 * r['mean_B']:.1f}", f"{100 * r['diff']:+.1f}",
                   f"[{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}]", f"{r['p']:.4f}", f"{r['p_holm']:.4f}",
                   "" if r["b"] is None else f"{r['b']} / {r['c']}"])
    print(t.get_string())
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
