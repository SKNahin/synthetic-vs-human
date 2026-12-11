"""IFEval scoring (Zhou et al., 2023) using the public evaluator code.

Order of preference for the checker implementation:
  1. ``third_party/instruction_following_eval`` - the official google-research
     code, fetched by ``scripts/fetch_official_ifeval.sh`` (Apache-2.0).
  2. ``lm_eval.tasks.ifeval`` - the copy shipped with lm-evaluation-harness.

Reported metrics (all in [0, 1]):
  prompt_strict, inst_strict, prompt_loose, inst_loose
plus per-instruction-group ("tier0", e.g. ``keywords``) accuracies.
"""
from __future__ import annotations

import collections
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import REPO_ROOT
from .io_utils import get_logger

log = get_logger("ifeval")

_REGISTRY = None
_SOURCE = None


def load_registry():
    """Return the ``instructions_registry`` module (INSTRUCTION_DICT) from the best source."""
    global _REGISTRY, _SOURCE
    if _REGISTRY is not None:
        return _REGISTRY
    tp = REPO_ROOT / "third_party"
    if (tp / "instruction_following_eval" / "instructions_registry.py").exists():
        if str(tp) not in sys.path:
            sys.path.insert(0, str(tp))
        from instruction_following_eval import instructions_registry  # type: ignore
        _REGISTRY, _SOURCE = instructions_registry, "official(google-research)"
    else:
        try:
            from lm_eval.tasks.ifeval import instructions_registry  # type: ignore
            _REGISTRY, _SOURCE = instructions_registry, "lm_eval"
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "No IFEval checker found. Run `bash scripts/fetch_official_ifeval.sh` "
                "(or `pip install lm_eval[ifeval]`)."
            ) from e
    log.info(f"IFEval checkers loaded from: {_SOURCE}")
    _ensure_nltk()
    return _REGISTRY


def evaluator_source() -> str:
    load_registry()
    return _SOURCE or "unknown"


def _ensure_nltk():
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            try:
                nltk.download("punkt_tab", quiet=True)
            except Exception:
                pass
    except Exception as e:  # pragma: no cover
        log.warning(f"nltk setup problem: {e}")


@dataclass
class IFEvalExample:
    key: int
    prompt: str
    instruction_id_list: List[str]
    kwargs: List[Dict[str, Any]]


def load_ifeval(path: str | Path, n_prompts: Optional[int] = None) -> List[IFEvalExample]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in d["kwargs"]]
            rows.append(IFEvalExample(int(d["key"]), d["prompt"], list(d["instruction_id_list"]), kws))
    rows.sort(key=lambda r: r.key)
    if n_prompts is not None and n_prompts < len(rows):
        rows = rows[:n_prompts]  # deterministic subset (first N by key)
    return rows


def _check(example: IFEvalExample, response: str, loose: bool) -> List[bool]:
    reg = load_registry()
    if loose:
        r = response.split("\n")
        variants = [
            response,
            response.replace("*", ""),
            "\n".join(r[1:]).strip(),
            "\n".join(r[:-1]).strip(),
            "\n".join(r[1:-1]).strip(),
            "\n".join(r[1:]).strip().replace("*", ""),
            "\n".join(r[:-1]).strip().replace("*", ""),
            "\n".join(r[1:-1]).strip().replace("*", ""),
        ]
    else:
        variants = [response]
    follow = []
    for idx, iid in enumerate(example.instruction_id_list):
        cls = reg.INSTRUCTION_DICT[iid]
        inst = cls(iid)
        inst.build_description(**example.kwargs[idx])
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=example.prompt)
        ok = False
        for v in variants:
            try:
                if v.strip() and inst.check_following(v):
                    ok = True
                    break
            except Exception as e:  # a checker crashing counts as "not followed"
                log.debug(f"checker {iid} raised {e!r}")
        follow.append(ok)
    return follow


def score_responses(examples: Sequence[IFEvalExample], responses: Dict[int, str]) -> Dict[str, Any]:
    """Compute IFEval metrics for {key: response}."""
    per_example = []
    agg = {m: [0, 0] for m in ("prompt_strict", "inst_strict", "prompt_loose", "inst_loose")}
    tier0 = {"strict": collections.defaultdict(lambda: [0, 0]), "loose": collections.defaultdict(lambda: [0, 0])}
    tier1 = {"strict": collections.defaultdict(lambda: [0, 0]), "loose": collections.defaultdict(lambda: [0, 0])}
    for ex in examples:
        resp = responses.get(ex.key, "") or ""
        strict = _check(ex, resp, loose=False)
        loose = _check(ex, resp, loose=True)
        agg["prompt_strict"][0] += int(all(strict)); agg["prompt_strict"][1] += 1
        agg["prompt_loose"][0] += int(all(loose)); agg["prompt_loose"][1] += 1
        agg["inst_strict"][0] += sum(strict); agg["inst_strict"][1] += len(strict)
        agg["inst_loose"][0] += sum(loose); agg["inst_loose"][1] += len(loose)
        for iid, s, l in zip(ex.instruction_id_list, strict, loose):
            g = iid.split(":")[0]
            tier0["strict"][g][0] += int(s); tier0["strict"][g][1] += 1
            tier0["loose"][g][0] += int(l); tier0["loose"][g][1] += 1
            tier1["strict"][iid][0] += int(s); tier1["strict"][iid][1] += 1
            tier1["loose"][iid][0] += int(l); tier1["loose"][iid][1] += 1
        per_example.append({
            "key": ex.key,
            "instruction_id_list": ex.instruction_id_list,
            "follow_instruction_list_strict": strict,
            "follow_all_strict": all(strict),
            "follow_instruction_list_loose": loose,
            "follow_all_loose": all(loose),
            "empty_response": not resp.strip(),
        })
    metrics = {m: (c / t if t else float("nan")) for m, (c, t) in agg.items()}
    metrics["n_prompts"] = len(examples)
    metrics["n_instructions"] = agg["inst_strict"][1]
    metrics["n_empty_responses"] = sum(p["empty_response"] for p in per_example)
    return {
        "metrics": metrics,
        "tier0_strict": {k: v[0] / v[1] for k, v in sorted(tier0["strict"].items())},
        "tier0_loose": {k: v[0] / v[1] for k, v in sorted(tier0["loose"].items())},
        "tier1_strict": {k: v[0] / v[1] for k, v in sorted(tier1["strict"].items())},
        "per_example": per_example,
        "evaluator": evaluator_source(),
    }
