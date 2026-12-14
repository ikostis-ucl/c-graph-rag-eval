# c-graph-rag-eval

Evaluation code of the C-Graph-RAG paper ([c-graph-rag](https://github.com/ikostis-ucl/c-graph-rag)).
It scores the run files of every method on the same metrics, and builds the tables and figures of the paper from the scored results.

Packages are managed with uv:

```bash
uv sync
```

## Paper tables and figures

```bash
uv run src/paper.py [--results results] [--out paper]
```

This writes every table and figure of the paper that comes from evaluation data to `paper/`, from the scored results in `results/`.
`results/` is not tracked: `src/evaluate.py` writes it from the run files of the methods (see [Evaluation](#evaluation)).

| Output | In the paper | Split |
|---|---|---|
| `budget.pdf` | Figure 3, budget range | cwq-eval |
| `beam.pdf` | Figure 4, beam width and edge limit, time per part of the retrieval | cwq-eval |
| `chain.tex` | Table 1, complete-chain hit | cwq-test |
| `correctness.tex` | Table 2, correctness | cwq-test |
| `accuracy_tokens.pdf` | Figure 5, correctness against context tokens | cwq-test |
| `time.pdf` | Figure 6, correctness against retrieval time | cwq-test |
| `ablation.tex` | Table 3, ablation and primal gap of the greedy warm-start | cwq-test |
| `cases_type.tex` | Table 4, entity-type filtering | cwq-test-node |
| `cases_rel.tex` | Table 5, relation coverage | cwq-test-edge |
| `cases.md` | the tables of [Context tokens with query-specific constraints](#context-tokens-with-query-specific-constraints) (footnote of Sec. 5.3) | cwq-test-node, cwq-test-edge |
| `gamma.md` | the table of [Length penalty](https://github.com/ikostis-ucl/c-graph-rag#length-penalty) in the c-graph-rag README (footnote of Sec. 5.1) | cwq-eval |

The console also prints the share of selections that CP-SAT proves optimal on cwq-test at each budget and the number of queries of each case study.
Of several scored results of the same run setting, the latest one judged under the current scoring rules is used.
Significance marks are exact McNemar tests on correctness, Holm-adjusted within a table (`src/significance.py`).
What each output holds is in the docstring of `src/paper.py`.

## Setup

To score run files, copy `.env.example` to `.env` (not tracked) and set `MISTRAL_API_KEY`, the judge's key, and `CGRAG_DATA`, the `data/` directory of [c-graph-rag-data](https://github.com/ikostis-ucl/c-graph-rag-data).

## Run files

Every method writes one JSON file per dataset and budget, with one entry per question.
The format is specified in `src/run_format.py`.

## Evaluation

```bash
uv run src/evaluate.py [RUN.json ...]
```

Without arguments it takes every `*.json` under `input/logs/` (the run files of the methods, as `input/logs/<method>/<dataset>/`), at any depth, except in hidden folders (superseded runs, such as `.stale-dataset/`).
A run that already has a result in `results/` for the same run content, the same gold of its questions, the same judge and the same scoring rules is skipped; `--force` evaluates it again.
The table shows the runs evaluated in that pass; `--all` adds the stored results of the skipped ones.
This scores each run on retrieval (hit, answer recall, complete-chain hit), generation (LLM judge accuracy and F1, string hit and F1), context tokens and retrieval time.
In the paper, correctness is the judge's accuracy (`llm_hit`) and complete-chain hit is `chain_hit`.
It writes the means to `results/<method>__<dataset>__B<budget>__<generator>__<time>__<run hash>.json` and the per-question scores to the `.jsonl` next to it; `<time>` is when the evaluation started.
The judge's verdicts on a run are kept in `cache/judge/<hash>.jsonl`, where the hash covers the run file's content, the judge model and the prompt, so a run is judged once.
Verdicts are also shared across runs in `cache/judge/shared__<hash>.jsonl` (judge model and prompt): a prediction already judged for the same question and gold answers in any run gets the same verdict without a call, as the judge at temperature 0 would give.
A verdict is reused only for the same question, gold answers and prediction, so a question whose gold changes is judged again.
An answer that names an unnamed node only by its placeholder of the context (`#1`, or `Florida vacationers #2` copied from a fact) counts as a wrong answer: the judge never sees it, and the string scores do not match it.
This needs the node names, read from `nodes.csv` of the dataset; a name that itself contains `#k` (`Blue Yodel #6`) is an answer like any other.
`--no-judge` skips the API calls.

## Significance

```bash
uv run src/significance.py A.json B.json [A.json B.json ...]
```

Paired tests between runs already scored by `evaluate.py`, question by question, on the difference B - A of each pair (default metrics: `llm_hit`, `hit`, `answer_recall_multi`).
A 0/1 metric gets the exact McNemar test, any other the paired permutation test; each difference also gets a 95% paired bootstrap interval, and the p-values are Holm-adjusted over the pairs of the call.
The resamples are seeded, so a call gives the same numbers each time; `--out` writes the rows as JSON.
The full description is in the docstring of `src/significance.py`.

## Context tokens with query-specific constraints

This section reports the correctness and the context length of the runs of the C-Graph-RAG paper that evaluate its two query-specific constraints, entity-type filtering (138 test queries) and relation coverage (613 test queries), on the test queries whose constraint input is correct.
The tables are `cases.md`, written by `src/paper.py`.
SubgraphRAG has no token budget, so its single run appears under every budget $B$.

### Correctness

Correctness (%), the highest per budget in bold and the second highest in italics. A * marks a significant difference of the constrained run from the unconstrained one (exact McNemar test over queries, Holm-adjusted, $p < 0.05$).

Entity-type filtering:

| Method | B50 | B75 | B125 | B250 | B500 |
|---|---:|---:|---:|---:|---:|
| SubgraphRAG | *71.7* | 71.7 | 71.7 | 71.7 | 71.7 |
| Ours | 63.8 | *73.2* | *78.3* | *81.2* | *79.0* |
| Ours (constrained) | **79.7**\* | **80.4** | **81.2** | **81.9** | **82.6** |

Relation coverage:

| Method | B50 | B75 | B125 | B250 | B500 |
|---|---:|---:|---:|---:|---:|
| SubgraphRAG | **76.5** | **76.5** | *76.5* | *76.5* | 76.5 |
| Ours | 62.2 | 69.8 | 74.7 | **79.8** | **82.4** |
| Ours (constrained) | *73.9*\* | *75.7*\* | **78.0** | **79.8** | *80.8* |

### Context tokens

Mean context tokens (± standard deviation), the fewest per budget in bold and the second fewest in italics.

Entity-type filtering:

| Method | B50 | B75 | B125 | B250 | B500 |
|---|---:|---:|---:|---:|---:|
| SubgraphRAG | 744 ± 85 | 744 ± 85 | 744 ± 85 | 744 ± 85 | 744 ± 85 |
| Ours | *42 ± 9* | *66 ± 10* | *112 ± 16* | *220 ± 46* | *419 ± 129* |
| Ours (constrained) | **35 ± 11** | **51 ± 19** | **67 ± 35** | **84 ± 66** | **90 ± 81** |

Relation coverage:

| Method | B50 | B75 | B125 | B250 | B500 |
|---|---:|---:|---:|---:|---:|
| SubgraphRAG | 776 ± 143 | 776 ± 143 | 776 ± 143 | 776 ± 143 | 776 ± 143 |
| Ours | *42 ± 7* | *66 ± 8* | *111 ± 13* | *220 ± 36* | *416 ± 115* |
| Ours (constrained) | **37 ± 12** | **58 ± 18** | **92 ± 36** | **167 ± 86** | **263 ± 174** |

As the budget grows, the constrained context stays shorter than the unconstrained one.
A constrained run reaches about the correctness of an unconstrained run at a larger budget with a fraction of its tokens, most markedly with entity-type filtering.
