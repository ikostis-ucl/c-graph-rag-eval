"""LLM judge of the generated answers, through the Mistral chat completions API.

For each question the judge reads the question, the gold answers and the prediction, and returns which gold
answers the prediction gives and how many of the answers it gives are correct. Aliases, rewordings and the
order of the answers do not matter. From that:
  llm_hit     some gold answer is given (accuracy)
  llm_recall  share of the gold answers given
  llm_f1      F1 of llm_recall and the share of the predicted answers that are correct

The verdicts of a run are kept in cache/judge/<hash>.jsonl, one line per question with the model version
the API reports. The hash covers the content of the run file, the judge model and the prompt text, so a
changed run, model or prompt gets a new file and a run is judged once. Each line also holds a hash of the
message the judge read (question, gold answers, prediction); a verdict is reused only if that message is
unchanged and the verdict fits the current gold, so a rebuilt questions.jsonl is judged again.

The judge never sees a placeholder answer (#1, an unnamed node of the context; metrics.split_placeholders): the
evaluator sends the prediction without those answers, and each one counts as a predicted answer that is wrong.
"""
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_MODEL = "mistral-medium-2604"  # Mistral Medium 3.5, pinned (the -latest alias moves)
CACHE = Path(__file__).resolve().parent.parent / "cache" / "judge"

SYSTEM = """You grade the answer of a question-answering system against the gold answers of the question.
A predicted answer is correct if it refers to the same entity, value or concept as one of the gold answers:
aliases, abbreviations, rewordings, differences in spelling or case, and the order of the answers do not matter.
Extra explanation in the prediction is ignored; only the answers it commits to count.
A refusal or a statement that the answer is unknown gives no answer.
Reply with a JSON object only:
{"gold_found": [true or false for each gold answer, in the order given],
 "n_predicted": number of distinct answers the prediction gives,
 "n_correct": number of those that match some gold answer}"""


USER = "Question: {question}\n\nGold answers:\n{gold}\n\nPrediction:\n{prediction}"


def user_message(question, answers, prediction):
    gold = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(answers))
    return USER.format(question=question, gold=gold, prediction=prediction)


def clarified_message(question, answers, prediction):
    """The message asked again after a reply that does not fit the gold (a gold answer with commas read as
    several): each gold answer quoted, and their number stated."""
    gold = "\n".join(f"{i + 1}. {json.dumps(a, ensure_ascii=False)}" for i, a in enumerate(answers))
    n = len(answers)
    return (USER.format(question=question, gold=gold, prediction=prediction)
            + f"\n\nThere {'is' if n == 1 else 'are'} {n} gold answer{'' if n == 1 else 's'}:"
            " each numbered line is one answer, commas included.")


def message_hash(question, answers, prediction):
    return hashlib.sha256(user_message(question, answers, prediction).encode()).hexdigest()[:16]


def scores(verdict, n_gold, dropped=0):
    """The scores of a verdict, with `dropped` placeholder answers added to the predicted answers as wrong ones."""
    found = verdict["gold_found"]
    recall = sum(found) / n_gold
    n_predicted = verdict["n_predicted"] + dropped
    precision = verdict["n_correct"] / n_predicted if n_predicted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"llm_hit": float(any(found)), "llm_recall": recall, "llm_f1": f1}


def valid(verdict, n_gold):
    return (isinstance(verdict, dict) and isinstance(verdict.get("gold_found"), list)
            and len(verdict["gold_found"]) == n_gold and all(isinstance(x, bool) for x in verdict["gold_found"])
            and isinstance(verdict.get("n_predicted"), int) and isinstance(verdict.get("n_correct"), int)
            and 0 <= verdict["n_correct"] <= verdict["n_predicted"])


class Progress:
    """The count of judged questions on stderr: one line rewritten in place on a terminal, else every 25."""

    def __init__(self, n, reused, out=sys.stderr):
        self.n, self.reused, self.out, self.k, self.start = n, reused, out, 0, time.monotonic()
        self.live = out.isatty()
        self.show()

    def show(self):
        line = f"  judged {self.k}/{self.n} ({self.reused} reused or empty), {time.monotonic() - self.start:.0f} s"
        self.out.write(f"\r{line}" if self.live else f"{line}\n")
        self.out.flush()

    def step(self):
        self.k += 1
        if self.live or self.k % 25 == 0 or self.k == self.n:
            self.show()

    def end(self):
        if self.live:
            self.out.write("\n")
            self.out.flush()


class Judge:
    def __init__(self, model=DEFAULT_MODEL, api_key=None, workers=4, retries=6, client=None):
        self.model, self.workers, self.retries = model, workers, retries
        self.api_key = api_key or os.environ.get("MISTRAL_API_KEY")
        if not self.api_key and client is None:
            raise RuntimeError("MISTRAL_API_KEY is not set (see .env.example)")
        self.client = client or httpx.Client(timeout=120)
        self.lock = threading.Lock()

    def verdict_file(self, run_hash):
        blob = json.dumps([run_hash, self.model, SYSTEM, USER])
        return CACHE / f"{hashlib.sha256(blob.encode()).hexdigest()[:16]}.jsonl"

    def shared_file(self):
        """The verdicts of every run, by message (question, gold answers and prediction), for this judge model and
        prompt: a prediction already judged in another run gets the same verdict without a call, as the judge at
        temperature 0 would give."""
        blob = json.dumps([self.model, SYSTEM, USER])
        return CACHE / f"shared__{hashlib.sha256(blob.encode()).hexdigest()[:16]}.jsonl"

    def ask(self, question, answers, prediction):
        """The verdict on one prediction, and the model version that gave it. After a reply that does not fit the
        gold, the question is asked with clarified_message (at temperature 0 the same message gets the same reply)."""
        message = user_message(question, answers, prediction)
        for attempt in range(self.retries):
            body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]}
            r = self.client.post(API_URL, json=body, headers={"Authorization": f"Bearer {self.api_key}"})
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt + random.random()))
                continue
            r.raise_for_status()
            try:
                reply = r.json()
                verdict = json.loads(reply["choices"][0]["message"]["content"])
            except (KeyError, json.JSONDecodeError):
                verdict, reply = None, {}
            if valid(verdict, len(answers)):
                return verdict, reply.get("model", self.model)
            message = clarified_message(question, answers, prediction)
        raise RuntimeError(f"no valid verdict after {self.retries} attempts for: {question}")

    def score_all(self, run_hash, items):
        """items: (id, question, answers, prediction, dropped) of every question of a run, where prediction has
        no placeholder answer and dropped is the number of placeholder answers taken out of it.

        Returns the scores, in order, and the verdict file with the model versions that wrote it.
        An empty prediction gives no answer and is not sent.
        """
        path = self.verdict_file(run_hash)
        done = {}
        if path.exists():
            with open(path) as f:
                for line in f:
                    entry = json.loads(line)
                    done[entry["id"]] = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        shared_path, shared = self.shared_file(), {}
        if shared_path.exists():
            with open(shared_path) as f:
                for line in f:
                    entry = json.loads(line)
                    shared[entry["message"]] = entry

        def judge(item):
            qid, question, answers, prediction, _ = item
            message = message_hash(question, answers, prediction)
            known = shared.get(message)
            if known is not None and valid(known["verdict"], len(answers)):
                verdict, served = known["verdict"], known["model"]
            else:
                verdict, served = self.ask(question, answers, prediction)
                with self.lock, open(shared_path, "a") as f:
                    f.write(json.dumps({"message": message, "verdict": verdict, "model": served}) + "\n")
            entry = {"id": qid, "message": message, "verdict": verdict, "model": served}
            with self.lock, open(path, "a") as f:
                f.write(json.dumps(entry) + "\n")
            return entry

        def reusable(item):
            entry = done.get(item[0])
            return (entry is not None and entry.get("message") == message_hash(*item[1:4])
                    and valid(entry["verdict"], len(item[2])))

        todo = [x for x in items if x[3].strip() and not reusable(x)]
        show = Progress(len(todo), len(items) - len(todo))
        with ThreadPoolExecutor(self.workers) as pool:
            for future in as_completed([pool.submit(judge, x) for x in todo]):
                entry = future.result()
                done[entry["id"]] = entry
                show.step()
        show.end()
        out, served = [], set()
        for qid, _, answers, prediction, dropped in items:
            if prediction.strip():
                verdict = done[qid]["verdict"]
                served.add(done[qid]["model"])
            else:
                verdict = {"gold_found": [False] * len(answers), "n_predicted": 0, "n_correct": 0}
            out.append(scores(verdict, len(answers), dropped))
        return out, {"verdicts": str(path), "served_models": sorted(served)}
