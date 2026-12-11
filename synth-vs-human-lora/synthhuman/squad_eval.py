"""SQuAD-v2 scoring that can share an already-loaded generation backend."""
from __future__ import annotations

import collections
import random
import re
import statistics
import string

from .io_utils import get_logger, read_json, write_json, write_jsonl

log = get_logger("squad_eval")


def _norm(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _scores(prediction: str, answers: list[str]) -> tuple[float, float]:
    pred = _norm(prediction).split()
    em = float(any(" ".join(pred) == _norm(a) for a in answers))
    best = 0.0
    for answer in answers:
        gold = _norm(answer).split()
        common = sum((collections.Counter(pred) & collections.Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return em, best


def evaluate_squad_with_backend(cfg, run_id: str, backend, *, n_trials: int, temperature: float,
                                top_p: float, seed: int) -> None:
    """Generate and score SQuAD without loading another model/engine."""
    ev = cfg.evaluation
    protocol = {"n_trials": n_trials, "temperature": temperature, "top_p": top_p}
    out_json = cfg.squad_dir / f"{run_id}.json"
    if out_json.exists() and read_json(out_json).get("evaluation_protocol") == protocol:
        log.info("[%s] matching repeated-sampling SQuAD result exists; skipping", run_id)
        return
    from datasets import load_dataset
    rows = [dict(r) for r in load_dataset(cfg.data.get("squad_v2_id", "rajpurkar/squad_v2"), split="validation")
            if r["answers"]["text"]]
    rows = random.Random(int(ev.get("squad_seed", 2027))).sample(rows, min(int(ev.get("squad_n_examples", 1000)), len(rows)))
    conversations = [[{"role": "user", "content": f"Answer the question using only the provided context. Give only a short answer.\n\nContext: {r['context']}\n\nQuestion: {r['question']}\n\nAnswer:"}] for r in rows]
    trial_metrics = []
    cfg.squad_dir.mkdir(parents=True, exist_ok=True)
    for trial in range(n_trials):
        outs = backend.chat_generate(conversations, temperature=temperature, top_p=top_p,
                                     max_tokens=int(ev.get("squad_max_new_tokens", 32)), seed=seed + trial)
        pairs = [_scores(o.text, r["answers"]["text"]) for r, o in zip(rows, outs)]
        em, f1 = zip(*pairs)
        trial_metrics.append({"exact_match": statistics.mean(em), "f1": statistics.mean(f1)})
        write_jsonl(cfg.squad_dir / f"{run_id}.trial{trial + 1}.responses.jsonl", [
            {"id": r["id"], "prediction": o.text, "answers": r["answers"]["text"], "exact_match": x, "f1": y}
            for r, o, (x, y) in zip(rows, outs, pairs)])
    means = {k: statistics.mean(t[k] for t in trial_metrics) for k in ("exact_match", "f1")}
    stds = {k: statistics.stdev(t[k] for t in trial_metrics) if n_trials > 1 else 0.0 for k in means}
    write_json(out_json, {"run_id": run_id, "dataset": "rajpurkar/squad_v2", "split": "validation",
                          "answerable_only": True, "n_examples": len(rows), "sample_seed": int(ev.get("squad_seed", 2027)),
                          "metrics": means, "metrics_std": stds, "trials": trial_metrics,
                          "evaluation_protocol": protocol})
    log.info("[%s] SQuAD mean EM=%.4f F1=%.4f (shared engine)", run_id, means["exact_match"], means["f1"])
