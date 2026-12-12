"""Unit tests for the CPU-only parts of the pipeline.  Run:  pytest -q tests/"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from synthhuman.prompts import (NOINPUT, build_answer_messages, build_generation_messages, build_sft_messages,  # noqa: E402
                                parse_generation, parse_instruction_generation)
from synthhuman.text_filters import (RougeLDeduper, heuristic_reject_reason, rouge_l, rouge_tokenize,  # noqa: E402
                                     word_ngrams)


# ----------------------------------------------------------------------------- ROUGE-L
def test_rouge_l_matches_rouge_score_package():
    pytest.importorskip("rouge_score")
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    pairs = [
        ("Write a poem about the sea.", "Write a short poem about the sea at night."),
        ("List three facts about honeybees", "Give me three facts about honey bees"),
        ("Translate this sentence to French", "What is the capital of France?"),
        ("same text", "same text"),
    ]
    for a, b in pairs:
        ref = sc.score(a, b)["rougeL"].fmeasure
        assert abs(rouge_l(a, b) - ref) < 1e-9, (a, b, ref, rouge_l(a, b))


def test_deduper_threshold_and_bound():
    d = RougeLDeduper(threshold=0.7)
    d.add_many(["Write a poem about the sea.", "Explain how photosynthesis works.", "List three uses of copper."])
    dup, sim, match = d.is_duplicate("Write a poem about the sea")
    assert dup and sim > 0.7 and match.startswith("Write a poem")
    dup, sim, _ = d.is_duplicate("Describe the economy of medieval Venice in detail.")
    assert not dup and sim < 0.7
    # exact threshold is NOT a duplicate (Self-Instruct uses strictly greater than 0.7)
    d2 = RougeLDeduper(threshold=0.7)
    d2.add("a b c d e f g h i j")
    dup, sim, _ = d2.is_duplicate("a b c d e f g x y z")  # LCS 7 / 10 -> F1 = 0.7
    assert abs(sim - 0.7) < 1e-9 and not dup
    assert d.n_bound_skips >= 0 and d.n_full_computations >= 1


def test_tokenizer_and_ngrams():
    assert rouge_tokenize("Hello, World! It's 2024.") == ["hello", "world", "it", "s", "2024"]
    assert word_ngrams("a b c d", 3) == {"a b c", "b c d"}
    assert word_ngrams("a b", 3) == set()


# ----------------------------------------------------------------------------- heuristics
@pytest.mark.parametrize("inst,reason", [
    ("Write a short story about a dragon who learns to cook.", None),
    ("Hi there", "too_short"),
    ("Describe the image shown below.", "blacklist:image"),
    ("Please plot the sales numbers.", "blacklist:plot"),
    ("Write a program that sorts a list.", "write_a_program"),
    ("- list three fruits please", "starts_with_punctuation"),
    ("Écrire une phrase en français s'il vous plaît.", "non_ascii_start"),
    ("word " * 151, "too_long"),
])
def test_heuristics(inst, reason):
    assert heuristic_reject_reason(inst) == reason


# ----------------------------------------------------------------------------- parsing
def test_parse_generation_variants():
    txt = "Instruction: Name three planets.\nInput: <noinput>\nOutput: Mars, Venus and Jupiter."
    p = parse_generation(txt)
    assert p == {"instruction": "Name three planets.", "input": "", "output": "Mars, Venus and Jupiter."}
    # markdown bold, Example header, trailing extra example cut off
    txt = ("Example 9\n**Instruction:** Summarize the passage.\n**Input:** The cat sat on the mat. It purred.\n"
           "**Output:** A cat sat and purred.\n\nExample 10\nInstruction: another")
    p = parse_generation(txt)
    assert p["instruction"] == "Summarize the passage."
    assert p["input"].startswith("The cat")
    assert p["output"] == "A cat sat and purred."
    # multi-line output preserved
    txt = "Instruction: Write two lines.\nInput: <noinput>\nOutput: line one\nline two"
    assert parse_generation(txt)["output"] == "line one\nline two"
    # malformed
    assert parse_generation("Sure, here you go!") is None
    assert parse_generation("Instruction: only this") is None
    assert parse_generation("") is None
    # output containing field markers is rejected
    assert parse_generation("Instruction: a b c d\nInput: x\nOutput: y\nInput: z") is None


def test_prompt_builder_and_sft_messages():
    demos = [{"id": f"d{i}", "instruction": f"Question {i}?", "input": "", "output": f"Answer {i}."} for i in range(3)]
    msgs = build_generation_messages(demos, "open_qa")
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    u = msgs[1]["content"]
    assert "Example 1" in u and "Example 4" in u and NOINPUT in u and 'category "open_qa"' in u
    assert "Answer 0" not in u  # seed answers must not prompt-copy into synthetic answers
    assert parse_instruction_generation("Instruction: Name three planets.\nInput: <noinput>") == {
        "instruction": "Name three planets.", "input": ""}
    answer = build_answer_messages("Name three planets.", "", "open_qa")
    assert "Name three planets." in answer[1]["content"] and "Answer:" in answer[1]["content"]
    sft = build_sft_messages({"instruction": "Summarize.", "input": "Some text.", "output": "Short."})
    assert sft[0]["content"] == "Summarize.\n\nSome text." and sft[1]["content"] == "Short."


# ----------------------------------------------------------------------------- config
def test_configs_load_and_key_conditions():
    from synthhuman.config import load_config
    for name in ("full", "fallback", "smoke"):
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        assert cfg.name == name
    cfg = load_config(ROOT / "configs" / "full.yaml")
    assert cfg.key_conditions("qwen3b") == ["human", "syn-qwen3b", "syn-qwen7b"]
    assert cfg.key_conditions("llama8b") == ["human", "syn-llama3b", "syn-llama8b"]
    assert cfg.models["qwen7b"].is_large and not cfg.models["qwen3b"].is_large
    assert cfg.all_seeds == [42]   # full.yaml trains each condition once (extra_seeds: [])


def test_manifest_counts_full_config(tmp_path):
    """The full config must enumerate exactly the runs budgeted in the proposal."""
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "05_build_run_manifest.py"), "--config",
                          str(ROOT / "configs" / "full.yaml"), "--format", "lines"], capture_output=True, text=True,
                         cwd=ROOT)
    assert out.returncode == 0, out.stderr
    rows = [l.split("|") for l in out.stdout.strip().splitlines()]
    groups = {}
    for r in rows:
        groups[r[-1]] = groups.get(r[-1], 0) + 1
    assert groups == {"main": 20, "contam": 12, "mixture": 6}, groups


# ----------------------------------------------------------------------------- IFEval scoring
def test_ifeval_scoring_with_official_or_lmeval_checkers():
    try:
        from synthhuman.ifeval_scoring import IFEvalExample, load_registry, score_responses
        load_registry()
    except ImportError:
        pytest.skip("IFEval checker code not available (run scripts/fetch_official_ifeval.sh)")
    ex = [
        IFEvalExample(1, "Answer in lowercase.", ["change_case:english_lowercase"], [{}]),
        IFEvalExample(2, "Use 2 bullets and no commas.", ["detectable_format:number_bullet_lists", "punctuation:no_comma"],
                      [{"num_bullets": 2}, {}]),
        IFEvalExample(3, "End with P.S.", ["detectable_content:postscript"], [{"postscript_marker": "P.S."}]),
    ]
    resp = {1: "all lowercase here", 2: "* one\n* two, with comma", 3: "Body.\n\nP.S. bye"}
    r = score_responses(ex, resp)
    m = r["metrics"]
    assert m["prompt_strict"] == pytest.approx(2 / 3)
    assert m["inst_strict"] == pytest.approx(3 / 4)
    assert m["n_instructions"] == 4 and m["n_empty_responses"] == 0
    assert r["tier0_strict"]["punctuation"] == 0.0 and r["tier0_strict"]["change_case"] == 1.0
    # loose scoring strips first/last line -> the comma line can be removed
    assert m["prompt_loose"] >= m["prompt_strict"]
