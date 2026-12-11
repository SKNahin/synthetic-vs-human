"""Two-stage synthetic instruction/answer prompt construction and parsing."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

NOINPUT = "<noinput>"

# Dolly-15K categories and short descriptions shown to the generator.
CATEGORY_DESCRIPTIONS: Dict[str, str] = {
    "brainstorming": "open-ended idea generation; the answer lists several ideas or options",
    "classification": "assign the given items or the subject of the question to categories",
    "closed_qa": "answer a question using ONLY the information in the provided Input passage",
    "creative_writing": "write an original story, poem, letter, dialogue, or other creative text",
    "general_qa": "answer a general question that may have a subjective or open-ended answer",
    "information_extraction": "extract specific facts or a list from the provided Input passage",
    "open_qa": "answer a factual question from general world knowledge (no Input passage)",
    "summarization": "summarize the provided Input passage",
}
CATEGORIES_WITH_INPUT = {"closed_qa", "information_extraction", "summarization"}

SYSTEM_PROMPT = (
    "You are a careful data annotator who writes new, diverse, high-quality examples "
    "for instruction-tuning a language model. You follow the requested format exactly."
)


def format_example(ex: Dict, idx: Optional[int] = None) -> str:
    inp = (ex.get("input") or "").strip()
    header = f"Example {idx}\n" if idx is not None else ""
    return (
        f"{header}Instruction: {ex['instruction'].strip()}\n"
        f"Input: {inp if inp else NOINPUT}\n"
        f"Output: {ex['output'].strip()}"
    )


def format_instruction_demo(ex: Dict, idx: Optional[int] = None) -> str:
    """Render only a seed task, deliberately excluding its human-written answer."""
    inp = (ex.get("input") or "").strip()
    header = f"Example {idx}\n" if idx is not None else ""
    return f"{header}Instruction: {ex['instruction'].strip()}\nInput: {inp if inp else NOINPUT}"


def build_instruction_messages(demos: Sequence[Dict], category: str) -> List[Dict[str, str]]:
    """Ask for one novel task, using instruction-only human seed demonstrations."""
    desc = CATEGORY_DESCRIPTIONS.get(category, category)
    needs_input = category in CATEGORIES_WITH_INPUT
    k = len(demos)
    demo_block = "\n\n".join(format_instruction_demo(d, i + 1) for i, d in enumerate(demos))
    input_rule = (
        "Because this category needs a passage to work on, write a realistic, self-contained Input "
        "passage of a few sentences (never a URL, never a placeholder)."
        if needs_input
        else f"This category normally needs no input; write exactly {NOINPUT} on the Input line."
    )
    user = (
        f"Below are {k} human-written task seeds in the category \"{category}\" ({desc}). "
        f"Their answers are intentionally omitted.\n\n"
        f"{demo_block}\n\n"
        f"Now write ONE new task (Example {k + 1}) in the SAME category.\n"
        f"Requirements:\n"
        f"- The new instruction must be substantially different from every seed above: do not paraphrase one, "
        f"and choose a different topic and task framing. It must be solvable with text only (no images, files, links or drawings).\n"
        f"- {input_rule}\n"
        f"- Reply with exactly two fields starting with \"Instruction:\" and \"Input:\" and nothing else."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# Backwards-compatible public name for callers outside this repository.
build_generation_messages = build_instruction_messages


def build_answer_messages(instruction: str, inp: str, category: str) -> List[Dict[str, str]]:
    """Ask the generator to answer one accepted synthetic task without examples."""
    input_block = f"\n\nInput:\n{inp.strip()}" if inp.strip() else ""
    user = (
        f"Provide a correct, complete, and helpful final answer to this {category} task. "
        f"Answer the task directly. Do not mention data generation, do not restate the instruction, "
        f"and do not add labels such as 'Answer:' or 'Output:'.\n\n"
        f"Instruction:\n{instruction.strip()}{input_block}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_PARSE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?Instruction:?(?:\*\*)?\s*:?\s*(?P<instruction>.*?)\n+\s*(?:\*\*)?Input:?(?:\*\*)?\s*:?\s*(?P<input>.*?)\n+\s*(?:\*\*)?Output:?(?:\*\*)?\s*:?\s*(?P<output>.*)",
    flags=re.DOTALL | re.IGNORECASE,
)
_STOP_RE = re.compile(r"\n\s*(?:\*\*)?(?:Example\s+\d+|Instruction:)", flags=re.IGNORECASE)
_INSTRUCTION_ONLY_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?Instruction:?(?:\*\*)?\s*:?\s*(?P<instruction>.*?)"
    r"\n+\s*(?:\*\*)?Input:?(?:\*\*)?\s*:?\s*(?P<input>.*)",
    flags=re.DOTALL | re.IGNORECASE,
)


def parse_instruction_generation(text: str) -> Optional[Dict[str, str]]:
    """Parse an instruction-only generation reply into ``instruction`` and ``input``."""
    if not text or not text.strip():
        return None
    t = re.sub(r"^\s*(?:\*\*)?Example\s+\d+(?:\*\*)?\s*\n", "", text.strip(), flags=re.IGNORECASE)
    m = _INSTRUCTION_ONLY_RE.search("\n" + t)
    if not m:
        return None
    instruction = m.group("instruction").strip("* ").strip()
    inp = m.group("input").strip()
    inp = re.split(r"\n\s*(?:\*\*)?(?:Output|Instruction):", inp, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if inp.lower().strip("<> ") in {"noinput", "no input", "none", "n/a", ""}:
        inp = ""
    if not instruction:
        return None
    return {"instruction": instruction, "input": inp}


def parse_generation(text: str) -> Optional[Dict[str, str]]:
    """Parse 'Instruction:/Input:/Output:' from a model reply; None if malformed."""
    if not text or not text.strip():
        return None
    t = text.strip()
    # Tolerate a leading "Example N" header
    t = re.sub(r"^\s*(?:\*\*)?Example\s+\d+(?:\*\*)?\s*\n", "", t, flags=re.IGNORECASE)
    if not t.lower().lstrip("* ").startswith("instruction"):
        # model may have prefixed commentary; find the first Instruction: marker
        m = re.search(r"(?:^|\n)\s*(?:\*\*)?Instruction", t, flags=re.IGNORECASE)
        if not m:
            return None
        t = t[m.start():].lstrip()
    m = _PARSE_RE.search("\n" + t)
    if not m:
        return None
    instruction = m.group("instruction").strip()
    inp = m.group("input").strip()
    output = m.group("output")
    # Cut off anything that looks like the beginning of another example
    stop = _STOP_RE.search(output)
    if stop:
        output = output[: stop.start()]
    output = output.strip()
    if inp.lower().strip("<> ") in {"noinput", "no input", "none", "n/a", ""}:
        inp = ""
    # strip stray markdown emphasis around the whole field
    instruction = instruction.strip("* ").strip()
    if not instruction or not output:
        return None
    # The output must not itself contain the field markers (sign of a confused reply)
    if re.search(r"(?:^|\n)\s*(?:Input|Output|Instruction):", output, flags=re.IGNORECASE):
        return None
    return {"instruction": instruction, "input": inp, "output": output}


def build_sft_messages(ex: Dict) -> List[Dict[str, str]]:
    """Turn a training example into a user/assistant chat pair (no system prompt;
    the model's chat template adds its own default system message if it has one)."""
    inp = (ex.get("input") or "").strip()
    user = ex["instruction"].strip()
    if inp:
        user = f"{user}\n\n{inp}"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": ex["output"].strip()}]
