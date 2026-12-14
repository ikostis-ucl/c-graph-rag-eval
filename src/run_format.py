"""The run file every method writes, and the gold it is scored against.

A run file is one JSON object for one method on one graph at one budget:

{
  "method":    "c-graph-rag",            name of the method
  "dataset":   "cwq-test",               graph directory in the data repo (data/<dataset>/)
  "budget":    1000,                     token budget B of the context; null for a method that takes none
  "generator": "model-name",             LLM that wrote the predictions
  "queries": [                           one entry per question of the dataset, each exactly once
    {
      "id":               "WebQTest-832_...",       question id, as in data/<dataset>/questions.jsonl
      "nodes":            [4557, 107222],           ids of the selected nodes
      "edges":            [[107222, "rel", 4557]],  selected edges as [head, relation, tail]; [] if none
      "context":          "...",                    the text passed to the generator ("" if empty)
      "retrieval_time_s": 0.42,                     wall-clock time of retrieval for this question
      "prediction":       "ans: 2014 World Series"  the generator's raw output
    }
  ]
}

The retrieved nodes are `nodes` together with the endpoints of `edges`, so a method that selects triples
only may leave `nodes` empty. The generator writes one answer per line, each prefixed with "ans: ".
Further keys (e.g. a solver status) are allowed and ignored.
"""
import csv
import hashlib
import json
from pathlib import Path

RUN_KEYS = {"method": str, "dataset": str, "budget": (int, float, type(None)), "generator": str, "queries": list}
QUERY_KEYS = {"id": (str, int), "nodes": list, "edges": list, "context": str,
              "retrieval_time_s": (int, float), "prediction": str}


class RunError(ValueError):
    pass


def load_gold(data_dir, dataset):
    """Questions of a dataset by id: question, answers, a_nodes, facts, type (CWQ only)."""
    path = Path(data_dir) / dataset / "questions.jsonl"
    with open(path) as f:
        return {q["id"]: q for q in map(json.loads, f)}


def load_names(data_dir, dataset):
    """The name of each node of a dataset, by node id, as the context writes it: the first line of its text
    without "- name: " (PRIME), or "" for an unnamed node (unnamed column True; its text is a Freebase id)."""
    names = []
    with open(Path(data_dir) / dataset / "nodes.csv", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row["node"]) != i:
                raise RunError(f"{dataset}/nodes.csv: node {row['node']} on row {i}")
            if row.get("unnamed") == "True":
                names.append("")
                continue
            text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
            first = text.split("\n", 1)[0]
            names.append(first[len("- name: "):] if first.startswith("- name: ") else text)
    return names


def load_run(path, gold):
    """A run file, checked against the format above and against the questions of its dataset."""
    run = json.loads(Path(path).read_text())
    for key, kind in RUN_KEYS.items():
        if not isinstance(run.get(key), kind):
            raise RunError(f"{path}: '{key}' missing or not {kind}")
    seen = set()
    for i, q in enumerate(run["queries"]):
        for key, kind in QUERY_KEYS.items():
            if not isinstance(q.get(key), kind):
                raise RunError(f"{path}: query {i}: '{key}' missing or not {kind}")
        if q["id"] in seen:
            raise RunError(f"{path}: question {q['id']} appears twice")
        seen.add(q["id"])
        if any(not (isinstance(e, list) and len(e) == 3) for e in q["edges"]):
            raise RunError(f"{path}: question {q['id']}: an edge is not [head, relation, tail]")
    missing, extra = set(gold) - seen, seen - set(gold)
    if missing or extra:
        raise RunError(f"{path}: {len(missing)} questions of {run['dataset']} missing, {len(extra)} not in it")
    return run


def retrieved_nodes(q):
    return set(q["nodes"]) | {e[0] for e in q["edges"]} | {e[2] for e in q["edges"]}


def run_hash(run):
    """Hash of the content of a run (independent of key order and whitespace in the file)."""
    return hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
