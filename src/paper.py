"""The tables and figures of the C-Graph-RAG paper (Sec. 5) that come from evaluation data, from the results of
evaluate.py in results/.

    uv run src/paper.py [--results DIR] [--out DIR]

A run is found by its method, dataset, budget and, for c-graph-rag, the variant its run file name gives (solver,
-element, -typed, -rel, -w<width>, -h<hub>, -g<gamma>); of several results of the same run setting, the latest judged
one under the current scoring rules and the o200k_base tokenizer is used (runs without answers and superseded runs, in
a hidden folder such as .stale-dataset/, are left out).
Correctness is the share of answers an LLM judge finds correct (llm_hit), complete-chain hit the share of questions
whose retrieved edges join every query entity node to the same answer node (chain_hit), both in %.
Significance is the exact McNemar test on correctness, question by question, Holm-adjusted over the comparisons of a
table (src/significance.py); a mark * is p < 0.05 after adjustment.
Per budget, bold and italic mark the highest and second highest value.

Written to --out (default paper/), each table a booktabs tabular* stretched to \\linewidth, as in the paper:
  budget.pdf           Figure 3 (fig:budget): the budget sweep of ours on cwq-eval (B = 50 up to 6000), correctness and
                       mean context tokens against B
  beam.pdf             Figure 4 (fig:beam): left, the beam sweep on cwq-eval (width x edge limit, gamma = 0.1),
                       correctness against the mean retrieval time per query, both averaged over the budgets; right, the
                       mean time per query of each part of the retrieval on cwq-eval at gamma = 0.05, W = 25, H = 200
  chain.tex            Table 1 (tab:chain): complete-chain hit on cwq-test, budgets as columns, one row per method (a
                       baseline without a budget repeated at every budget)
  correctness.tex      Table 2 (tab:correct): the same for correctness; * marks ours against the most accurate baseline
                       without a budget (SubgraphRAG)
  accuracy_tokens.pdf  Figure 5 (fig:acctokens): correctness against the mean context tokens on cwq-test, whiskers of
                       one standard deviation of the tokens, and the Pareto front
  time.pdf             Figure 6 (fig:time): correctness against the mean retrieval time per query on cwq-test
  ablation.tex         Table 3 (tab:ablation): ours against greedy selection, element-level scoring and gamma = 0 on
                       cwq-test, complete-chain hit and correctness (* against ours), and the mean primal gap of greedy
                       to the CP-SAT optimum
  cases_type.tex       Table 4 (tab:casetype): correctness with and without entity-type filtering (cwq-test-node)
  cases_rel.tex        Table 5 (tab:caserel): correctness with and without relation coverage (cwq-test-edge, the
                       cwq-test runs read on its questions); * with the constraint against without
  cases.md             the tables of the README section "Context tokens with query-specific constraints" (the
                       footnote of Sec. 5.3): Tables 4 and 5 and the mean context tokens of the same runs
  gamma.md             the table of the section "Length penalty" of the c-graph-rag README (the footnote on gamma in
                       Sec. 5.1): the gamma sweep on cwq-eval, complete-chain hit and correctness averaged over the
                       budgets
The console also prints the counts and claims of the text: the share of proven optimal selections of ours on cwq-test
("CP-SAT proves every selection optimal", Sec. 5.2) and the number of queries of each case study (Sec. 5.3).
An output whose runs are missing is written with -- cells or skipped, and the missing runs are printed.
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib

from evaluate import ROOT, SCORING, TIMERS
from significance import holm, mcnemar

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator, ScalarFormatter  # noqa: E402

BUDGETS = [50, 75, 125, 250, 500]
BUDGETS_SWEEP = [50, 75, 125, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000]   # budget.pdf, cwq-eval
GAMMA = 0.05                                                  # set by the gamma sweep on cwq-eval (gamma.md)
SWEEP_GAMMA = 0.1                                             # the gamma of the beam sweep (beam.pdf, left)
WIDTH, HUB = 25, 200                                          # the beam width and hub limit of c-graph-rag, by default
NAMED_WIDTH, NAMED_HUB = 50, 200                              # the width and hub of a run whose file name has no -w/-h
NAMED_GAMMA = 0.1                                             # the gamma of a run whose file name has no -g
TOKENIZER = "o200k_base"                                      # the default of evaluate.py
OURS = "c-graph-rag"
UNBUDGETED = ["subgraph-rag", "six-et-al", "residual-retrieval"]
BUDGETED = ["taiwo", "carrot"]
PLAIN = {OURS: "Ours", "subgraph-rag": "SubgraphRAG", "six-et-al": "Six et al.", "residual-retrieval": "Sei et al.",
         "taiwo": "Taiwo et al.", "carrot": "CARROT"}
# one color per method, fixed (categorical slots 1-6, checked for color-vision deficiency), and one marker each
COLOR = {OURS: "#2a78d6", "subgraph-rag": "#eb6834", "six-et-al": "#1baf7a", "residual-retrieval": "#eda100",
         "taiwo": "#e87ba4", "carrot": "#008300"}
MARKER = {OURS: "o", "subgraph-rag": "s", "six-et-al": "^", "residual-retrieval": "D", "taiwo": "v", "carrot": "P"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SIZE = (4.8, 2.6)                                             # inches: the 12.2 cm text width of an LNCS page


class Result:
    """One evaluated run: its summary (results/*.json) and, when read, its per-question rows (the .jsonl)."""

    def __init__(self, path, summary):
        self.path, self.s = path, summary
        self._rows = None

    @property
    def rows(self):
        if self._rows is None:
            with open(self.path.with_suffix(".jsonl")) as f:
                self._rows = {r["id"]: r for r in map(json.loads, f)}
        return self._rows


def variant(summary):
    """(solver, scoring, typed, relations, gamma, width, hub) of a c-graph-rag run, from its run file name."""
    part = Path(summary["run_file"]).stem.split("__")[1]       # e.g. cp-sat-beam-search-element-typed-w25-h400-g0.05
    g = re.search(r"-g([0-9.]+)$", part)
    w, h = re.search(r"-w([0-9]+)", part), re.search(r"-h([0-9]+)", part)
    return ("greedy" if part.startswith("greedy") else "cp-sat", "element" if "-element" in part else "path",
            "-typed" in part, "-rel" in part, float(g.group(1)) if g else NAMED_GAMMA,
            int(w.group(1)) if w else NAMED_WIDTH, int(h.group(1)) if h else NAMED_HUB)


def load(results):
    """Result per setting (method, dataset, budget, variant): the latest judged one under the current scoring and the
    paper's tokenizer, of a run with answers (not --no-generate) that is not superseded (a run file in a hidden folder
    such as .stale-dataset/) and, for c-graph-rag, of the beam-search candidates. On a tie of evaluated_at (one
    evaluate.py pass stamps all its runs alike), the run file written last."""
    found, rank = {}, {}
    for f in sorted(results.glob("*.json")):
        s = json.loads(f.read_text())
        run_file = Path(s["run_file"]) if Path(s["run_file"]).is_absolute() else ROOT / s["run_file"]
        if (s.get("judge") is None or s.get("scoring") != SCORING or s.get("tokenizer") != TOKENIZER
                or s.get("generator") in (None, "none") or any(x.startswith(".") for x in Path(s["run_file"]).parts)):
            continue
        if s["method"] == OURS and "-beam-search" not in run_file.stem.split("__")[1]:
            continue
        key = (s["method"], s["dataset"], s["budget"], variant(s) if s["method"] == OURS else None)
        r = (s["evaluated_at"], run_file.stat().st_mtime if run_file.exists() else 0.0)
        if key not in found or r > rank[key]:
            found[key], rank[key] = Result(f, s), r
    return found


class Runs:
    def __init__(self, found):
        self.found, self.missing = found, []

    def get(self, method, dataset, budget=None, solver="cp-sat", scoring="path", typed=False, relations=False,
            gamma=GAMMA, width=WIDTH, hub=HUB):
        v = (solver, scoring, typed, relations, gamma, width, hub) if method == OURS else None
        r = self.found.get((method, dataset, budget, v))
        if r is None:
            self.missing.append(f"{method} {dataset} B{budget}" + ("" if v is None else f" {v}"))
        return r


def mean(r, metric, ids=None):
    """The mean of a per-question metric, in %, over ids (default: every question); answer_recall_multi over the
    questions with two or more answers."""
    rows = [r.rows[i] for i in (ids if ids is not None else r.rows)]
    if metric == "answer_recall_multi":
        values = [x["answer_recall"] for x in rows if x["n_answers"] > 1]
    else:
        values = [x[metric] for x in rows]
    return 100 * sum(values) / len(values)


def tokens(r):
    return r.s["all"]["tokens"]


def tokens_sd(r, ids=None):
    """The sample standard deviation of the context tokens over ids (default: every question)."""
    return statistics.stdev(r.rows[i]["tokens"] for i in (ids if ids is not None else r.rows))


def compare(pairs):
    """Holm-adjusted McNemar p-values on llm_hit of each pair (A, B, ids)."""
    ps = []
    for a, b, ids in pairs:
        ids = sorted(ids if ids is not None else set(a.rows) & set(b.rows))
        ps.append(mcnemar([a.rows[i]["llm_hit"] for i in ids], [b.rows[i]["llm_hit"] for i in ids])[0])
    return holm(ps)


def cell(x, star=False, mark=""):
    """A value in %, bold for mark "b", italic for mark "i", with the significance mark when star (of no width, so
    that the values stay aligned and the columns narrow)."""
    if x is None:
        return "--"
    text = {"b": "\\textbf{%.1f}", "i": "\\textit{%.1f}"}.get(mark, "%.1f") % x
    return text + ("\\rlap{$^{*}$}" if star else "")


def marks(rows):
    """The mark of each value of a group of rows (one list of values per row, one value per budget), per budget, "b"
    for the highest and "i" for the second highest as printed (equal values share a mark), "" otherwise."""
    ranked = []
    for col in zip(*rows):
        col = [None if v is None else round(v, 1) for v in col]
        top = sorted({v for v in col if v is not None}, reverse=True)[:2]
        ranked.append(["b" if v is not None and v == top[0] else "i" if v is not None and v in top[1:] else ""
                       for v in col])
    return [list(r) for r in zip(*ranked)]


def best_unbudgeted(runs, dataset="cwq-test"):
    present = [(m, runs.get(m, dataset)) for m in UNBUDGETED]
    present = [(m, r) for m, r in present if r is not None]
    return max(present, key=lambda x: x[1].s["all"]["llm_hit"]) if present else (None, None)


METRIC = {"llm_hit": "Correctness", "hit": "HitRate", "chain_hit": "Complete-chain hit", "answer_recall_multi": "Multi-answer recall"}


def budgets_head(first=None, groups=1):
    return (f"{first} & " if first else "") + "Method & " + " & ".join(f"B{b}" for b in BUDGETS * groups)


def tabular_wide(cols, *head):
    """The opening of a booktabs table stretched to the line width, its column gaps spread evenly (at least 2pt)."""
    return ["\\setlength{\\tabcolsep}{1pt}", f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{cols}}}", "\\toprule", *head, "\\midrule"]


def table_main(runs, metric):
    """One metric (chain_hit or llm_hit) on cwq-test, budgets as columns, one row per method; the value of a method
    without a budget repeats at every budget (the context tokens are in the figure). Per budget, the highest value is
    bold, the second highest italic; for llm_hit, * marks ours against the most accurate baseline without a budget."""
    ours = [runs.get(OURS, "cwq-test", b) for b in BUDGETS]
    _, base = best_unbudgeted(runs)
    stars = [False] * len(BUDGETS)
    if base is not None and metric == "llm_hit":
        idx = [i for i, r in enumerate(ours) if r is not None]
        for i, p in zip(idx, compare([(base, ours[i], None) for i in idx])):
            stars[i] = p < 0.05
    rows = [(m, runs.get(m, "cwq-test")) for m in UNBUDGETED]
    rows = [(m, [r] * len(BUDGETS)) for m, r in rows if r is not None]   # the same run at every budget
    rows += [(m, ours if m == OURS else [runs.get(m, "cwq-test", b) for b in BUDGETS]) for m in [*BUDGETED, OURS]]
    lines = tabular_wide("l" + "r" * len(BUDGETS), budgets_head() + " \\\\")
    values = [[x and mean(x, metric) for x in r] for _, r in rows]
    for (m, _), vs, ms in zip(rows, values, marks(values)):
        lines.append(f"{PLAIN[m]} & " + " & ".join(cell(v, m == OURS and stars[n], mk)
                                                   for n, (v, mk) in enumerate(zip(vs, ms))) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular*}"]


def table_ablation(runs):
    """Table 3 (tab:ablation) on cwq-test, one row per budget: complete-chain hit and correctness of ours (CP-SAT, path
    scoring, gamma = GAMMA), greedy selection, element-level scoring and gamma = 0, then the primal gap of greedy.
    Per budget and metric, the highest bold and the second highest italic; * marks a variant against ours on
    correctness."""
    full = [runs.get(OURS, "cwq-test", b) for b in BUDGETS]
    variants = [("Ours", full), ("Greedy", [runs.get(OURS, "cwq-test", b, solver="greedy") for b in BUDGETS]),
                ("Element", [runs.get(OURS, "cwq-test", b, scoring="element") for b in BUDGETS]),
                ("$\\gamma = 0$", [runs.get(OURS, "cwq-test", b, gamma=0.0) for b in BUDGETS])]
    pairs = [(f, r, None) for _, rs in variants[1:] for f, r in zip(full, rs) if f is not None and r is not None]
    stars = dict(zip([id(r) for _, r, _ in pairs], [p < 0.05 for p in compare(pairs)]))
    cells = {}   # per metric, per variant, the printed cell of each budget
    for metric in ("chain_hit", "llm_hit"):
        values = [[r and mean(r, metric) for r in rs] for _, rs in variants]
        cells[metric] = [[cell(v, metric == "llm_hit" and stars.get(id(r), False), mk) for r, v, mk in zip(rs, vs, ms)]
                         for (_, rs), vs, ms in zip(variants, values, marks(values))]
    gaps = [f and g and primal_gap(f, g) for f, g in zip(full, variants[1][1])]
    n = len(variants)
    names = " & ".join(name for name, _ in variants)
    lines = tabular_wide("l" + "c" * (2 * n + 1),
                         f" & \\multicolumn{{{n}}}{{c}}{{{METRIC['chain_hit']}}} & \\multicolumn{{{n}}}{{c}}"
                         f"{{{METRIC['llm_hit']}}} & Primal gap \\\\",
                         f"\\cmidrule{{2-{n + 1}}}\\cmidrule{{{n + 2}-{2 * n + 1}}}\\cmidrule{{{2 * n + 2}-{2 * n + 2}}}",
                         f"Budget & {names} & {names} & Greedy \\\\")
    for k, b in enumerate(BUDGETS):
        row = [c[k] for metric in ("chain_hit", "llm_hit") for c in cells[metric]] + [cell(gaps[k])]
        lines.append(f"B{b} & " + " & ".join(row) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular*}"]


def primal_gap(a, b):
    """The mean primal gap of b to the optimum a, in %, over the questions both have a selection for: per question
    |z_a - z_b| / max(|z_a|, |z_b|), and 0 where both objectives are 0 (Berthold, 2006)."""
    ids = [i for i in a.rows if a.rows[i]["objective"] is not None and b.rows.get(i, {}).get("objective") is not None]
    gaps = [abs(za - zb) / max(abs(za), abs(zb)) if max(abs(za), abs(zb)) > 0 else 0.0
            for za, zb in ((a.rows[i]["objective"], b.rows[i]["objective"]) for i in ids)]
    return 100 * sum(gaps) / len(gaps) if gaps else None


def optimal(r):
    """The share of the questions with a candidate answer whose selection is proven optimal, in %."""
    solved = [x for x in r.rows.values() if x["status"] != "no_candidates"]
    return 100 * sum(x["status"] == "optimal" for x in solved) / len(solved) if solved else None


def markdown(head, rows):
    """A Markdown table: the header cells, then one list of cells per row, the first column left-aligned."""
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1),
            *("| " + " | ".join(r) + " |" for r in rows)]


def md_cell(text, mark="", star=False):
    """A cell of a Markdown table, bold for mark "b", italic for mark "i", with a significance mark when star."""
    return {"b": f"**{text}**", "i": f"*{text}*"}.get(mark, text) + ("\\*" if star else "")


def table_gamma(runs, gain=False):
    """The sweep of gamma on cwq-eval (CP-SAT, W = WIDTH, H = HUB), the table of the length-penalty section of the
    c-graph-rag README (Markdown): one column per gamma run at every budget, complete-chain hit and correctness as the
    mean over the budgets (with gain, the mean gain over gamma = 0 in points). Per row, the highest bold and the second
    highest italic."""
    found = {}
    for (m, d, b, v) in runs.found:
        if m == OURS and d == "cwq-eval" and v[:4] == ("cp-sat", "path", False, False) and v[5:] == (WIDTH, HUB):
            found.setdefault(v[4], set()).add(b)
    gammas = sorted(g for g, bs in found.items() if set(BUDGETS) <= bs)
    if not gammas or (gain and 0 not in gammas):
        runs.missing.append(f"{OURS} cwq-eval, every gamma at every budget")
        return None
    rs = {g: [runs.get(OURS, "cwq-eval", b, gamma=g) for b in BUDGETS] for g in gammas}
    shown = [g for g in gammas if g > 0] if gain else gammas
    rows = []
    for metric in ("chain_hit", "llm_hit"):
        base = [mean(r, metric) for r in rs[0]] if gain else [0] * len(BUDGETS)
        means = [[statistics.mean(mean(r, metric) - z for r, z in zip(rs[g], base))] for g in shown]
        rows.append([METRIC[metric]] + [md_cell(f"{m:+.1f}" if gain else f"{m:.1f}", mk)
                                        for (m,), (mk,) in zip(means, marks(means))])
    return markdown(["$\\gamma$"] + [f"{g:g}" for g in shown], rows)


def case_blocks(runs):
    """The two case studies (Sec. 5.3), (title, ids, rows): rows the most accurate baseline without a budget (repeated
    at every budget), ours without the constraint and ours with it, each (name, runs per budget); type on
    cwq-test-node, relations on cwq-test-edge (its graph is cwq-test's: the runs on cwq-test are read on its
    questions, ids)."""
    best, _ = best_unbudgeted(runs)
    rel = [runs.get(OURS, "cwq-test-edge", b, relations=True) for b in BUDGETS]
    specs = [("Entity-type filtering", "cwq-test-node", None, [runs.get(OURS, "cwq-test-node", b, typed=True) for b in BUDGETS]),
             ("Relation coverage", "cwq-test", next((set(r.rows) for r in rel if r is not None), None), rel)]
    blocks = []
    for title, dataset, ids, with_ in specs:
        base = best and runs.get(best, dataset)
        rows = ([(PLAIN[best], [base] * len(BUDGETS))] if base is not None else [])
        rows += [("Ours", [runs.get(OURS, dataset, b) for b in BUDGETS]), ("Ours (constr.)", with_)]
        blocks.append((title, ids, rows))
    return blocks


def case_correctness(runs):
    """Per case study, (title, ids, rows of (name, values, marks, stars)): correctness per budget, the highest bold and
    the second highest italic; * marks ours with the constraint against ours without it, Holm-adjusted within the
    study (its table)."""
    out = []
    for title, ids, rows in case_blocks(runs):
        pairs = [(a, c, ids) for a, c in zip(rows[-2][1], rows[-1][1]) if a is not None and c is not None]
        stars = dict(zip([id(c) for _, c, _ in pairs], [p < 0.05 for p in compare(pairs)]))
        values = [[r and mean(r, "llm_hit", ids) for r in rs] for _, rs in rows]
        out.append((title, ids, [(name, vs, ms, [k == len(rows) - 1 and stars.get(id(r), False) for r in rs])
                                 for k, ((name, rs), vs, ms) in enumerate(zip(rows, values, marks(values)))]))
    return out


def table_case(runs, k):
    """Table 4 (tab:casetype, k = 0) or Table 5 (tab:caserel, k = 1): correctness of a case study, budgets as
    columns, one row per method."""
    _, _, rows = case_correctness(runs)[k]
    lines = tabular_wide("l" + "r" * len(BUDGETS), budgets_head() + " \\\\")
    for name, vs, ms, ss in rows:
        lines.append(f"{name} & " + " & ".join(cell(v, s, m) for v, m, s in zip(vs, ms, ss)) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular*}"]


def cases_readme(runs):
    """The tables of the section "Context tokens with query-specific constraints" of the README (Markdown):
    correctness as in Tables 4 and 5, then the mean context tokens (± standard deviation), the fewest per budget bold
    and the second fewest italic."""
    head = ["Method"] + [f"B{b}" for b in BUDGETS]
    name = lambda n: n.replace("(constr.)", "(constrained)")
    lines = ["### Correctness", ""]
    for title, _, rows in case_correctness(runs):
        lines += [f"{title}:", "", *markdown(head, [[name(n)] + [md_cell("--" if v is None else f"{v:.1f}", m, s)
                                                               for v, m, s in zip(vs, ms, ss)]
                                                      for n, vs, ms, ss in rows]), ""]
    lines += ["### Context tokens", ""]
    for title, ids, rows in case_blocks(runs):
        values = [[r and -mean(r, "tokens", ids) for r in rs] for _, rs in rows]   # negated: the fewest first
        lines += [f"{title}:", "", *markdown(head, [[name(n)] + [md_cell("--" if r is None else "%.0f ± %.0f" % (
            mean(r, "tokens", ids) / 100, tokens_sd(r, ids)), m) for r, m in zip(rs, ms)]
            for (n, rs), ms in zip(rows, marks(values))]), ""]
    return lines[:-1]


def style(ax):
    """Recessive grid and axes, no top or right spine."""
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def correctness_series(runs):
    """The budgeted methods as {method: [(budget, correctness, tokens, tokens sd)]} and the methods without a budget
    as {method: (correctness, tokens, tokens sd)}, on cwq-test; None when ours is missing."""
    budgeted = {m: [(b, mean(r, "llm_hit"), tokens(r), tokens_sd(r))
                    for b, r in ((b, runs.get(m, "cwq-test", b)) for b in BUDGETS) if r is not None]
                for m in [OURS, *BUDGETED]}
    budgeted = {m: v for m, v in budgeted.items() if v}
    unbudgeted = {m: (mean(r, "llm_hit"), tokens(r), tokens_sd(r))
                  for m, r in ((m, runs.get(m, "cwq-test")) for m in UNBUDGETED) if r is not None}
    if OURS not in budgeted:
        return None
    return budgeted, unbudgeted


def pareto(points):
    """The points (tokens, correctness) that no other point beats, with fewer or as many tokens and a higher or equal
    correctness, by increasing tokens."""
    front = []
    for t, c in sorted(points, key=lambda x: (x[0], -x[1])):
        if not front or c > front[-1][1]:
            front.append((t, c))
    return front


def figure_accuracy_tokens(runs, path):
    """A Pareto plot of correctness (y) against mean context tokens (x, logarithmic, the budgets as ticks): every run
    a point with whiskers of one standard deviation of the tokens, labelled directly (ours with its budget), and the
    Pareto front as a step line."""
    data = correctness_series(runs)
    if data is None:
        return False
    budgeted, unbudgeted = data
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(SIZE[0], 1.9))
    series = {m: [(t, c, sd) for _, c, t, sd in vs] for m, vs in budgeted.items()}
    series.update({m: [(t, c, sd)] for m, (c, t, sd) in unbudgeted.items()})
    front = pareto([(t, c) for vs in series.values() for t, c, _ in vs])
    ax.plot([t for t, _ in front], [c for _, c in front], drawstyle="steps-post", color="#8a8984", linewidth=1.3, linestyle=":",
            zorder=1)
    label = {"color": INK, "fontsize": 6.5, "textcoords": "offset points",
             "bbox": {"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none"}}
    for m, vs in series.items():
        bars = ax.errorbar([t for t, _, _ in vs], [c for _, c, _ in vs], xerr=[sd for _, _, sd in vs], linestyle="none",
                           marker=MARKER[m], color=COLOR[m], markersize=5, markeredgecolor="white", markeredgewidth=0.5,
                           elinewidth=0.3, capsize=2, capthick=0.3, zorder=3)
        for part in (*bars[1], *bars[2]):   # a white edge keeps whiskers that nearly overlap (CARROT) as thin as the rest
            part.set_path_effects([patheffects.withStroke(linewidth=1.0, foreground="white")])
        t, c, _ = vs[-1]
        if m == OURS:
            for (b, *_), (t, c, _) in zip(budgeted[OURS], vs):
                ax.annotate(f"B{b}", (t, c), xytext=(0, 5), ha="center", va="bottom", **label)
            ax.annotate("Ours", (t, c), xytext=(3, -4), ha="left", va="top", fontweight="bold", **label)
        elif m in budgeted:   # the budgets above (Taiwo et al.) or below (CARROT) the points, flipped at B50 of Taiwo
            up = m == "taiwo"  # et al. and B75 of CARROT, which sit next to each other
            for (b, *_), (t, c, _) in zip(budgeted[m], vs):
                above = up != (b == (50 if up else 75))
                ax.annotate(f"B{b}", (t, c), xytext=(0, 5 if above else -5), ha="center",
                            va="bottom" if above else "top", **label)
            ax.annotate(PLAIN[m], (t, c), **({"xytext": (7, 0), "ha": "left", "va": "center"} if up else
                                             {"xytext": (13, -5), "ha": "left", "va": "top"}), **label)
        elif m == "residual-retrieval":   # below left of its point, clear of its whiskers and of Six et al. below it
            ax.annotate(PLAIN[m], (t, c), xytext=(-12, -3), ha="right", va="top", **label)
        else:
            ax.annotate(PLAIN[m], (t, c), xytext=(0, -5), ha="center", va="top", **label)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(BUDGETS))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(25, 1000)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Correctness (%)")
    ax.set_xlabel("Mean context tokens")
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    return True


def retrieval_time(r, field="retrieval_time_s"):
    """The mean of a per-question time of the results (evaluate.py: retrieval_time_s, and TIMERS for c-graph-rag),
    in seconds."""
    values = [x[field] for x in r.rows.values()]
    return sum(values) / len(values)


def figure_time(runs, path):
    """Correctness (y) against the mean retrieval time per query (x, logarithmic), every run of cwq-test a point,
    labelled directly as in accuracy_tokens.pdf."""
    data = correctness_series(runs)
    if data is None:
        return False
    budgeted, unbudgeted = data
    budget_style()
    fig, ax = plt.subplots(figsize=(SIZE[0], 2.1))
    series = {m: [(retrieval_time(runs.get(m, "cwq-test", b)), c) for b, c, _, _ in vs] for m, vs in budgeted.items()}
    series.update({m: [(retrieval_time(runs.get(m, "cwq-test")), c)] for m, (c, _, _) in unbudgeted.items()})
    label = {"color": INK, "fontsize": 6.5, "textcoords": "offset points",
             "bbox": {"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none"}}
    for m, vs in series.items():
        ax.plot([t for t, _ in vs], [c for _, c in vs], linestyle="none", marker=MARKER[m], color=COLOR[m],
                markersize=5, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        t, c = vs[-1]
        if m == OURS:
            for k, ((b, *_), (t, c)) in enumerate(zip(budgeted[OURS], vs)):
                ax.annotate(f"B{b}", (t, c), xytext=(-6 if k % 2 == 0 else 6, 0), ha="right" if k % 2 == 0 else "left",
                            va="center", **label)
            ax.annotate("Ours", (t, c), xytext=(0, 6), ha="center", va="bottom", fontweight="bold", **label)
        elif m == "residual-retrieval":
            ax.annotate(PLAIN[m], (t, c), xytext=(-6, 0), ha="right", va="center", **label)
        elif m in budgeted:   # the budgets alternate sides of the points as ours: left and right of the column of
            # Taiwo et al., below and above the row of CARROT (its first one to the left)
            for k, ((b, *_), (t, c)) in enumerate(zip(budgeted[m], vs)):
                side = k % 2 == 0
                if m == "taiwo" or k == 0:   # the first of CARROT left of its point, clear of its neighbor below
                    ax.annotate(f"B{b}", (t, c), xytext=(-6 if side else 6, 0), ha="right" if side else "left",
                                va="center", **label)
                else:
                    ax.annotate(f"B{b}", (t, c), xytext=(0, -6 if side else 6), ha="center",
                                va="top" if side else "bottom", **label)
            if m == "taiwo":
                ax.annotate(PLAIN[m], vs[-1], xytext=(0, 8), ha="center", va="bottom", **label)
            else:
                ax.annotate(PLAIN[m], (t, c), xytext=(8, 0), ha="left", va="center", **label)
        else:
            ax.annotate(PLAIN[m], (t, c), xytext=(0, 6 if m == "taiwo" else -5), ha="center",
                        va="bottom" if m == "taiwo" else "top", **label)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 16)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylim(5, 80)
    ax.set_ylabel("Correctness (%)")
    ax.set_xlabel("Retrieval time per query (s)")
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    return True


WIDTHS = [5, 25, 50, 100, 200]                                # the beam sweep of c-graph-rag (cgrag/sweeps/beam.py)
HUBS = [50, 100, 200, 400, 800]
SHADE = {5: "#b7d0f0", 25: "#7eaae4", 50: COLOR[OURS], 100: "#1b54a0", 200: "#0d3266"}   # one hue, light to dark
HUB_MARKER = {50: "v", 100: "s", 200: "o", 400: "D", 800: "^"}
PART_COLOR = {"Scoring": "#0072bd", "Beam search": "#d95319", "CP-SAT": "#edb120",   # beam.pdf (right), MATLAB's
              "Greedy": "#7e2f8e"}                             # default line colors


def beam_sweep(runs):
    """The settings (width, hub) of the beam sweep on cwq-eval with a run at every budget of BUDGETS: {width: [(hub,
    mean retrieval time per query, correctness as the mean over the budgets)]}, the hubs in order."""
    out = {}
    for w in WIDTHS:
        for h in HUBS:
            rs = [runs.found.get((OURS, "cwq-eval", b, ("cp-sat", "path", False, False, SWEEP_GAMMA, w, h))) for b in BUDGETS]
            if all(rs):
                out.setdefault(w, []).append((h, statistics.mean(retrieval_time(r) for r in rs),
                                              statistics.mean(mean(r, "llm_hit") for r in rs)))
    return out


def figure_beam(runs, path):
    """Left: the beam sweep on cwq-eval, correctness (y, mean over the budgets) against the mean retrieval time per
    query (x, logarithmic, mean over the budgets), one line per width (its color) through its hubs (their markers),
    both in legends. Right: the mean time per query of ours on cwq-eval at the setting of the sweep with the highest
    correctness (the fastest of a tie), one group of horizontal bars per B, one bar per part (logarithmic time axis): the
    greedy warm-start, CP-SAT after it, the scorer, and the whole beam search (the scorer included)."""
    sweep = beam_sweep(runs)
    if not sweep:
        return False
    budget_style()
    fig, (ax, fx) = plt.subplots(1, 2, figsize=(SIZE[0], 2.3), gridspec_kw={"width_ratios": [4.4, 3.6]})
    line = {k: v for k, v in LINE.items() if k != "markersize"}
    for w, pts in sweep.items():
        ax.plot([t for _, t, _ in pts], [c for _, _, c in pts], color=SHADE[w], **line)
        for h, t, c in pts:
            ax.plot([t], [c], marker=HUB_MARKER[h], color=SHADE[w], markersize=5, markeredgecolor="white",
                    markeredgewidth=0.5, linestyle="none", zorder=3)
    legend = {"frameon": False, "fontsize": 6.5, "labelcolor": INK, "handletextpad": 0.4, "borderaxespad": 0.2,
              "markerscale": 1}
    widths = ax.legend([plt.Line2D([], [], color=SHADE[w], **line) for w in sweep], [f"W{w}" for w in sweep],
                       loc="upper left", handlelength=1.2, **legend)
    hubs = sorted({h for pts in sweep.values() for h, _, _ in pts})
    ax.legend([plt.Line2D([], [], marker=HUB_MARKER[h], color=MUTED, markersize=5, linestyle="none",
                             markeredgecolor="white", markeredgewidth=0.5) for h in hubs],
              [f"H{h}" for h in hubs], loc="lower right", handlelength=0.8, **legend)
    ax.add_artist(widths)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 40]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Correctness (%)")
    ax.set_xlabel("Retrieval time per query (s)")
    _, _, w, h = max((c, -t, w, h) for w, pts in sweep.items() for h, t, c in pts)   # the most correct, then fastest
    rs = [(b, runs.found.get((OURS, "cwq-eval", b, ("cp-sat", "path", False, False, GAMMA, w, h)))) for b in BUDGETS]
    rs = [(b, r) for b, r in rs if r is not None]
    bs = [b for b, _ in rs]
    t = {f: [retrieval_time(r, f) for _, r in rs] for f in TIMERS}
    parts = (("Greedy", t["greedy_time_s"]),                                         # bottom to top
             ("CP-SAT", [a - b for a, b in zip(t["solve_time_s"], t["greedy_time_s"])]),
             ("Scoring", t["scoring_time_s"]),
             ("Beam search", t["growth_time_s"]))                                   # the scoring included
    floor = 1e-3                                                     # the left end of the logarithmic axis
    ys = [len(bs) - 1 - k for k in range(len(bs))]                   # B50 on top
    bar = 0.8 / len(parts)                                           # the bars of a B, Beam search on top
    for k, (name, xs) in enumerate(parts):
        off = (k - (len(parts) - 1) / 2) * bar
        fx.barh([y + off for y in ys], [x - floor for x in xs], left=floor, height=bar, color=PART_COLOR[name],
                edgecolor="white", linewidth=0.4, label=name, zorder=2)
    fx.set_xscale("log")
    fx.set_xlim(floor, 10)
    fx.set_ylim(-0.6, len(bs) - 0.4)
    fx.set_yticks(ys, [f"B{b}" for b in bs])
    fx.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10]))
    fx.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"$10^{{{round(math.log10(x))}}}$"))
    fx.xaxis.set_minor_locator(FixedLocator([m * 10.0 ** e for e in range(-3, 1) for m in range(2, 10)]))
    fx.xaxis.set_minor_formatter(NullFormatter())
    fx.set_xlabel("Retrieval time per query (s)")
    handles = dict(zip(*fx.get_legend_handles_labels()[::-1]))
    # rows in the order of the bars, filled by column: Beam search, Scoring // CP-SAT, Greedy
    order = [("Beam search", "Beam search (with scoring)"), ("CP-SAT", "CP-SAT"), ("Scoring", "Scoring"),
             ("Greedy", "Greedy")]
    parts_legend = fx.legend([handles[k] for k, _ in order], [n for _, n in order], loc="upper center",
                             ncol=2, frameon=False, fontsize=6.5, labelcolor=INK, handlelength=0.9, handletextpad=0.4,
                             columnspacing=1.2, borderaxespad=0.2)
    for a in (ax, fx):
        style(a)
    fx.grid(False, axis="y")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.canvas.draw()                                                # the legend above the panel, the axes below it
    box, pos = parts_legend.get_window_extent().transformed(fig.transFigure.inverted()), fx.get_position()
    fx.set_position([pos.x0, pos.y0, pos.width, pos.height - box.height - 0.005])
    parts_legend.set_bbox_to_anchor((pos.x0 + pos.width / 2, pos.y1 + 0.01), transform=fig.transFigure)
    fig.savefig(path)
    plt.close(fig)
    return True


def budget_runs(runs):
    """Our runs on cwq-eval (CP-SAT) over BUDGETS_SWEEP: (B, correctness, mean context tokens), the missing left out."""
    rs = [(b, runs.get(OURS, "cwq-eval", b)) for b in BUDGETS_SWEEP]
    return [(b, mean(r, "llm_hit"), tokens(r)) for b, r in rs if r is not None]


def budget_style():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})


LINE = {"markersize": 3.5, "markeredgecolor": "white", "markeredgewidth": 0.5, "linewidth": 0.6}
NOTE = {"fontsize": 6.5, "color": INK, "textcoords": "offset points"}


def figure_budget(runs, path):
    """The budget sweep on cwq-eval (CP-SAT), two panels over B with the budgets from 1000 up, where the budget no longer
    binds, shaded: correctness, with the gain of each step of B up to 1000 written above it, and the mean context tokens,
    with the line of a context that fills the budget dashed."""
    rs = budget_runs(runs)
    if not rs:
        return False
    budget_style()
    fig, (ax, fx) = plt.subplots(1, 2, figsize=(SIZE[0], 1.6), gridspec_kw={"width_ratios": [5, 3]})
    bs, ys, ts = zip(*rs)
    for a in (ax, fx):
        a.axvspan(1000, bs[-1] * 1.25, color=GRID, alpha=0.6, linewidth=0, zorder=0)
        a.set_xscale("log")
        a.set_xlim(bs[0] / 1.25, bs[-1] * 1.25)
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_locator(FixedLocator(bs))
        a.xaxis.set_minor_formatter(NullFormatter())
        a.tick_params(axis="x", which="minor", length=2)
        a.set_xlabel("Budget $B$ (tokens)")
    for a in (ax, fx):
        a.xaxis.set_major_locator(FixedLocator([50, 250, 1000, 4000]))
    ax.annotate("budget no\nlonger binds", (1000 * (bs[-1] * 1.25 / 1000) ** 0.5, 0.06), xycoords=("data", "axes fraction"),
                xytext=(0, 0), ha="center", va="bottom", **{**NOTE, "color": MUTED})
    ax.plot(bs, ys, marker="o", color=COLOR[OURS], **LINE)
    for (b0, y0), (b1, y1) in zip(zip(bs, ys), zip(bs[1:], ys[1:])):   # the gain of each step, above its middle
        if b1 > 1000:   # the budget no longer binds: the steps there say nothing about it
            continue
        below = b1 > 750   # the last step goes under the line, clear of the label of the step before it
        ax.annotate(f"{y1 - y0:+.1f}".replace("-", "−"), ((b0 * b1) ** 0.5, min(y0, y1) if below else max(y0, y1)),
                    xytext=(0, -4 if below else 4), ha="center", va="top" if below else "bottom", **{**NOTE, "fontsize": 6})
    ax.set_ylim(top=max(ys) + 2.5)
    ax.set_ylabel("Correctness (%)")
    fx.plot([bs[0], bs[-1]], [bs[0], bs[-1]], linestyle="--", color=MUTED, linewidth=0.5, zorder=1)
    fx.plot(bs, ts, marker="o", color=COLOR[OURS], **LINE)
    fx.set_yscale("log")
    fx.set_ylim(min(ts) / 1.3, bs[-1] * 1.25)
    fx.yaxis.set_major_locator(FixedLocator([50, 250, 1000, 4000]))
    fx.yaxis.set_major_formatter(ScalarFormatter())
    fx.yaxis.set_minor_locator(FixedLocator(bs))
    fx.yaxis.set_minor_formatter(NullFormatter())
    fx.tick_params(axis="y", which="minor", length=2)
    fx.set_ylabel("Mean context tokens")
    plt.setp(fx.get_yticklabels(), rotation=45, va="center")
    for a in (ax, fx):
        style(a)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "paper")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    found = load(args.results)
    outputs = [("chain.tex", lambda r: table_main(r, "chain_hit")), ("correctness.tex", lambda r: table_main(r, "llm_hit")),
               ("ablation.tex", table_ablation), ("cases_type.tex", lambda r: table_case(r, 0)),
               ("cases_rel.tex", lambda r: table_case(r, 1)), ("cases.md", cases_readme), ("gamma.md", table_gamma)]
    for name, make in outputs:
        runs = Runs(found)
        lines = make(runs)
        if lines is not None:
            (args.out / name).write_text("\n".join(lines) + "\n")
        print(name + (" skipped" if lines is None else "") + (f" (missing: {'; '.join(runs.missing)})" if runs.missing else ""))
    for name, make in (("budget.pdf", figure_budget), ("beam.pdf", figure_beam),
                       ("accuracy_tokens.pdf", figure_accuracy_tokens), ("time.pdf", figure_time)):
        runs = Runs(found)
        done = make(runs, args.out / name)
        print(name + ("" if done else " skipped") + (f" (missing: {'; '.join(runs.missing)})" if runs.missing else ""))
    runs = Runs(found)   # the counts and claims of the text of Sec. 5
    full = [runs.get(OURS, "cwq-test", b) for b in BUDGETS]
    print("proven optimal (% of the questions with a candidate answer), cwq-test: "
          + ", ".join(f"B{b} {optimal(r):.1f}" for b, r in zip(BUDGETS, full) if r is not None))
    for title, ids, rows in case_blocks(runs):
        r = next((r for r in rows[-1][1] if r is not None), None)
        if r is not None:
            print(f"{title}: {len(ids if ids is not None else r.rows)} queries")


if __name__ == "__main__":
    main()
