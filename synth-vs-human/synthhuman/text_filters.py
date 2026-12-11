"""Self-Instruct quality filters (Wang et al., 2023) and fast ROUGE-L de-duplication.

Heuristics mirror ``self_instruct/bootstrap_instructions.py`` of the original
Self-Instruct repository:

* discard instructions that are too short (<= 3 words) or too long (> 150 words)
* discard instructions that mention images / files / plots / etc. (keyword blacklist)
* discard instructions that start with "Write a program" (original heuristic),
  with punctuation, or with a non-ASCII character
* discard instructions whose ROUGE-L F1 with *any* existing instruction > 0.7

``RougeLDeduper`` keeps the pool of accepted instructions and answers
"is this candidate too similar to anything we already have?".  It is exact
w.r.t. ROUGE-L (same tokenisation as ``rouge_score``'s default tokenizer with
``use_stemmer=False``) but uses a cheap upper bound to skip most pairs:

    LCS(a, b) <= |multiset-intersection(a, b)|
    => F1 <= 2 * common / (len(a) + len(b))

so the full LCS is only computed for pairs whose bound exceeds the threshold.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Keyword blacklist from Self-Instruct (bootstrap_instructions.py)
BLACKLIST = [
    "image", "images", "graph", "graphs", "picture", "pictures", "file", "files",
    "map", "maps", "draw", "plot", "go to", "video", "audio", "music", "flowchart",
    "diagram",
]

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def rouge_tokenize(text: str) -> List[str]:
    """Same behaviour as rouge_score's default tokenizer (lowercase, keep [a-z0-9])."""
    return [t for t in _NON_ALNUM.sub(" ", text.lower()).split() if t]


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Classic O(len(a)*len(b)) LCS with a 1-row DP table."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(a_tokens: Sequence[str], b_tokens: Sequence[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    lcs = lcs_length(a_tokens, b_tokens)
    if lcs == 0:
        return 0.0
    p = lcs / len(b_tokens)
    r = lcs / len(a_tokens)
    return 2 * p * r / (p + r)


def rouge_l(a: str, b: str) -> float:
    return rouge_l_f1(rouge_tokenize(a), rouge_tokenize(b))


# --------------------------------------------------------------------------- heuristics
def find_word_in_string(w: str, s: str) -> bool:
    return re.compile(r"\b({0})\b".format(re.escape(w)), flags=re.IGNORECASE).search(s) is not None


def heuristic_reject_reason(
    instruction: str,
    min_words: int = 4,
    max_words: int = 150,
    blacklist: Iterable[str] = BLACKLIST,
) -> Optional[str]:
    """Return None if the instruction passes the Self-Instruct heuristics, else a reason."""
    inst = (instruction or "").strip()
    if not inst:
        return "empty"
    n_words = len(inst.split())
    if n_words < min_words:
        return "too_short"
    if n_words > max_words:
        return "too_long"
    for w in blacklist:
        if find_word_in_string(w, inst):
            return f"blacklist:{w}"
    if inst.lower().startswith("write a program"):
        return "write_a_program"
    if inst[0] in string.punctuation:
        return "starts_with_punctuation"
    if not inst[0].isascii():
        return "non_ascii_start"
    return None


# --------------------------------------------------------------------------- dedup
@dataclass
class _Entry:
    text: str
    tokens: List[str]
    counter: Counter
    length: int


@dataclass
class RougeLDeduper:
    """Pool of instructions with an exact-but-fast 'max ROUGE-L against pool' query."""

    threshold: float = 0.7
    entries: List[_Entry] = field(default_factory=list)
    n_full_computations: int = 0
    n_bound_skips: int = 0

    def __len__(self) -> int:
        return len(self.entries)

    def _make(self, text: str) -> _Entry:
        toks = rouge_tokenize(text)
        return _Entry(text=text, tokens=toks, counter=Counter(toks), length=len(toks))

    def add(self, text: str) -> None:
        self.entries.append(self._make(text))

    def add_many(self, texts: Iterable[str]) -> None:
        for t in texts:
            self.add(t)

    def max_similarity(self, text: str, return_match: bool = False) -> Tuple[float, Optional[str]] | float:
        """Exact max ROUGE-L F1 between `text` and the pool (bound-pruned)."""
        cand = self._make(text)
        best, best_text = 0.0, None
        if cand.length == 0:
            return (0.0, None) if return_match else 0.0
        for e in self.entries:
            if e.length == 0:
                continue
            common = sum((cand.counter & e.counter).values())
            bound = 2.0 * common / (cand.length + e.length)
            if bound <= best:  # cannot beat current best
                self.n_bound_skips += 1
                continue
            self.n_full_computations += 1
            f = rouge_l_f1(cand.tokens, e.tokens)
            if f > best:
                best, best_text = f, e.text
        return (best, best_text) if return_match else best

    def is_duplicate(self, text: str) -> Tuple[bool, float, Optional[str]]:
        """True if max ROUGE-L with the pool > threshold (Self-Instruct: strictly greater)."""
        cand = self._make(text)
        if cand.length == 0:
            return False, 0.0, None
        best, best_text = 0.0, None
        for e in self.entries:
            if e.length == 0:
                continue
            common = sum((cand.counter & e.counter).values())
            bound = 2.0 * common / (cand.length + e.length)
            if bound <= self.threshold and bound <= best:
                self.n_bound_skips += 1
                continue
            self.n_full_computations += 1
            f = rouge_l_f1(cand.tokens, e.tokens)
            if f > best:
                best, best_text = f, e.text
                if best > self.threshold:
                    return True, best, best_text  # early exit
        return False, best, best_text


# --------------------------------------------------------------------------- n-grams
def word_ngrams(text: str, n: int) -> set:
    toks = rouge_tokenize(text)
    if len(toks) < n:
        return set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def normalize_for_exact(text: str) -> str:
    return " ".join(rouge_tokenize(text))
