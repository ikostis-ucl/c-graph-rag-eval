"""Per-question scores that need no LLM: retrieval, string-based generation scores, tokens and time."""
import re
import string

from run_format import retrieved_nodes


def retrieval(q, gold):
    """Hit (some answer node retrieved), answer recall (share of the distinct answer nodes retrieved), and the
    precision (share of the retrieved nodes that are answer nodes; 0 for an empty retrieval) and F1 of the
    retrieved nodes against the answer nodes."""
    answers, retrieved = set(gold["a_nodes"]), retrieved_nodes(q)
    found = len(answers & retrieved)
    recall = found / len(answers)
    precision = found / len(retrieved) if retrieved else 0.0
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0
    return {"hit": float(found > 0), "answer_recall": recall, "precision": precision, "f1": f1}


def chain_hit(q, gold):
    """Complete-chain hit: some answer node is joined to every query entity node by the retrieved edges, in either
    direction (one connected component of the retrieved edges holds all query entity nodes and an answer node)."""
    parent = {}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for u, _, v in q["edges"]:
        parent.setdefault(u, u)
        parent.setdefault(v, v)
        parent[find(u)] = find(v)
    if not all(v in parent for v in gold["q_nodes"]):
        return {"chain_hit": 0.0}
    roots = {find(v) for v in gold["q_nodes"]}
    hit = len(roots) == 1 and any(a in parent and find(a) in roots for a in gold["a_nodes"])
    return {"chain_hit": float(hit)}


def normalize(s):
    """Lowercase, no punctuation, no articles, single spaces (as in the SubgraphRAG and G-Retriever scoring)."""
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def parse_prediction(text):
    """The answers of a prediction: its 'ans:' lines, or the whole text if there are none."""
    lines = [line.split("ans:", 1)[1].strip() for line in text.splitlines() if "ans:" in line]
    answers = [a for a in lines if a] if lines else [text.strip()]
    answers = [a for a in answers if a]
    return list(dict.fromkeys(answers))


LABEL = re.compile(r"(?<![\w#])#(\d+)(?!\d)")


def split_placeholders(q, names):
    """The predicted answers that name an entity, and the number of those that name one only by a placeholder.

    The context writes an unnamed node as a placeholder #k, numbered in order of first appearance, so with u
    unnamed nodes in the selection the labels are #1 to #u. A placeholder answer ("#1", "Florida vacationers #2")
    still holds a label once the names of the selected named nodes that contain "#" are cut out of it, ignoring
    case; a name that contains #k ("Blue Yodel #6", or "blue yodel #6") is not a placeholder. names[v] is the name of node v, "" for an unnamed node.
    """
    answers = parse_prediction(q["prediction"])
    selected = retrieved_nodes(q)
    unnamed = sum(not names[v] for v in selected)
    labels = {k for k in map(int, LABEL.findall(q["context"])) if 1 <= k <= unnamed}
    if not labels:
        return answers, 0
    # only a name holding "#" can hide or fake a label; a name of digits ("3") must not be cut out of "#3"
    named = sorted({names[v].lower() for v in selected if "#" in names[v]}, key=len, reverse=True)
    kept = []
    for a in answers:
        rest = a.lower()
        for name in named:
            rest = rest.replace(name, " ")
        if not any(int(k) in labels for k in LABEL.findall(rest)):
            kept.append(a)
    return kept, len(answers) - len(kept)


def string_scores(q, gold, names):
    """String Hit and F1 of the predicted answers against the gold answer strings.

    A gold answer matches a predicted answer if its normalized form is contained in the predicted one
    (SubgraphRAG, evaluate_results_corrected.py). Predicted answers are distinct after normalization, each
    matches at most one gold answer, and the matching is a maximum one, so the order of the answers does not
    matter. A placeholder answer (split_placeholders) matches no gold answer and counts as a wrong answer.
    """
    kept, dropped = split_placeholders(q, names)
    predicted = list(dict.fromkeys(p for p in map(normalize, kept) if p))
    answers = [normalize(a) for a in gold["answers"]]
    matched = max_matching([[j for j, p in enumerate(predicted) if a and a in p] for a in answers])
    n = len(predicted) + dropped
    precision = matched / n if n else 0.0
    recall = matched / len(answers)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"str_hit": float(matched > 0), "str_f1": f1}


def max_matching(options):
    """Size of a maximum matching; options[i] lists the predicted answers gold answer i may take."""
    owner = {}

    def take(i, seen):
        for j in options[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or take(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(take(i, set()) for i in range(len(options)))


def cost(q, budget, count_tokens):
    """Context tokens (counted by the evaluator, the same tokenizer for every method) and retrieval time; no
    over_budget without a budget."""
    tokens = count_tokens(q["context"])
    out = {"tokens": tokens, "empty": float(not q["context"].strip()), "retrieval_time_s": float(q["retrieval_time_s"])}
    if budget is not None:
        out["over_budget"] = float(tokens > budget)
    return out
