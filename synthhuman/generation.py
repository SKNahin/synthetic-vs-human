"""Text-generation backends: vLLM (fast, default) and plain HF transformers (fallback).

Both expose the same ``chat_generate`` API that takes a list of chat
conversations (list of {"role","content"} dicts) and returns one ``GenOutput``
per conversation.  Prompts are rendered with the model's own chat template and
passed to the engine as token ids, which avoids the double-BOS problem that
string prompts cause with Llama-3 templates.
"""
from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .io_utils import get_logger
from .prompts import NOINPUT

log = get_logger("generation")


@dataclass
class GenOutput:
    text: str
    finish_reason: str  # "stop" | "length" | "prompt_too_long" | "error"
    n_prompt_tokens: int = 0
    n_gen_tokens: int = 0


def render_chat(tokenizer, messages: Sequence[Dict[str, str]]) -> List[int]:
    """Chat template -> token ids with the generation prompt appended."""
    ids = tokenizer.apply_chat_template(list(messages), add_generation_prompt=True, tokenize=True)
    # Some tokenizers return a BatchEncoding / dict in newer transformers versions
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


class BaseBackend:
    name = "base"

    def __init__(self, model: str, seed: int = 0, max_model_len: Optional[int] = None, **kw):
        self.model = model
        self.seed = seed
        self.max_model_len = max_model_len

    def chat_generate(self, conversations: Sequence[Sequence[Dict[str, str]]], *, temperature: float,
                      top_p: float, max_tokens: int, seed: Optional[int] = None) -> List[GenOutput]:
        raise NotImplementedError

    def close(self):  # pragma: no cover
        pass


class VLLMBackend(BaseBackend):
    name = "vllm"

    def __init__(self, model: str, seed: int = 0, max_model_len: Optional[int] = 8192,
                 tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9,
                 dtype: str = "auto", enable_prefix_caching: bool = True,
                 lora_adapter: Optional[str] = None, **kw):
        super().__init__(model, seed, max_model_len)
        if lora_adapter:
            self._apply_blackwell_lora_workaround()
        from vllm import LLM  # heavy import, keep local

        kwargs = dict(
            model=model,
            tokenizer=model,
            dtype=dtype,
            seed=seed,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=False,
        )
        if enable_prefix_caching:
            kwargs["enable_prefix_caching"] = True
        self.lora_request = None
        if lora_adapter:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = int(kw.get("max_lora_rank", 64))
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest("experiment_adapter", 1, lora_adapter)
        log.info(f"Loading vLLM engine for {model} (tp={tensor_parallel_size}, max_len={max_model_len})")
        try:
            self.llm = LLM(**kwargs)
        except TypeError:  # very old vLLM without enable_prefix_caching
            kwargs.pop("enable_prefix_caching", None)
            self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    @staticmethod
    def _apply_blackwell_lora_workaround() -> None:
        """Avoid vLLM 0.12's PDL LoRA kernel on Blackwell (SM100) GPUs.

        The upstream vLLM LoRA Triton kernel enables programmatic dependent
        launch (PDL) for every GPU of compute capability >= SM90.  On B200
        (SM100), that path fails during Triton compilation in vLLM 0.12.  PDL
        is an optimization, not required for correctness, so disable it only
        for adapter evaluation on these GPUs.  This is intentionally a local,
        runtime patch: it neither modifies site-packages nor affects normal
        vLLM generation.
        """
        try:
            import torch
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
                return
            from vllm.lora.ops.triton_ops import utils as lora_triton_utils

            @functools.lru_cache
            def no_pdl_on_blackwell(device=None):
                return False

            lora_triton_utils.supports_pdl = no_pdl_on_blackwell
            # Usually these modules have not been imported yet.  Update an
            # already-imported binding too, so this remains safe if a newer
            # vLLM import order changes.
            for module_name in (
                "vllm.lora.ops.triton_ops.lora_expand_op",
                "vllm.lora.ops.triton_ops.lora_shrink_op",
                "vllm.lora.ops.triton_ops.fused_moe_lora_op",
            ):
                module = sys.modules.get(module_name)
                if module is not None:
                    module.supports_pdl = no_pdl_on_blackwell
            log.warning("B200/Blackwell detected: disabled vLLM LoRA PDL kernel workaround")
        except Exception as exc:  # Let vLLM report its own error if imports change.
            log.warning("Could not apply B200 LoRA compatibility workaround: %s", exc)

    def chat_generate(self, conversations, *, temperature, top_p, max_tokens, seed=None):
        from vllm import SamplingParams

        sp_kwargs = dict(temperature=float(temperature), top_p=float(top_p), max_tokens=int(max_tokens))
        if seed is not None:
            sp_kwargs["seed"] = int(seed)
        if temperature == 0:
            sp_kwargs.pop("top_p", None)
        sp = SamplingParams(**sp_kwargs)

        inputs, index_map, results = [], [], [None] * len(conversations)
        limit = (self.max_model_len or 10**9) - int(max_tokens)
        for i, conv in enumerate(conversations):
            ids = render_chat(self.tokenizer, conv)
            if len(ids) > limit:
                results[i] = GenOutput("", "prompt_too_long", len(ids), 0)
                continue
            inputs.append({"prompt_token_ids": ids})
            index_map.append(i)
        if inputs:
            outs = self.llm.generate(inputs, sp, use_tqdm=True, lora_request=self.lora_request)
            for i, o in zip(index_map, outs):
                c = o.outputs[0]
                results[i] = GenOutput(c.text, str(c.finish_reason or "stop"), len(o.prompt_token_ids or []),
                                       len(c.token_ids or []))
        return results  # type: ignore[return-value]


class HFBackend(BaseBackend):
    """Plain transformers generation. Slow; for smoke tests / machines without vLLM."""

    name = "hf"

    def __init__(self, model: str, seed: int = 0, max_model_len: Optional[int] = 8192,
                 batch_size: int = 8, dtype: str = "auto", device: Optional[str] = None,
                 lora_adapter: Optional[str] = None, **kw):
        super().__init__(model, seed, max_model_len)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if dtype == "auto":
            torch_dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        attn_impl = "sdpa"
        if self.device == "cuda" and torch_dtype in (torch.float16, torch.bfloat16):
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
            except Exception:
                pass
        log.info(f"Loading HF model {model} on {self.device} ({torch_dtype}, attention={attn_impl})")
        from .chat_format import dtype_kwargs
        self.hf_model = AutoModelForCausalLM.from_pretrained(
            model, attn_implementation=attn_impl, **dtype_kwargs(torch_dtype)
        ).to(self.device).eval()
        if lora_adapter:
            try:
                from peft import PeftModel
            except ImportError as e:
                raise ImportError("PEFT is required to evaluate a LoRA adapter.") from e
            self.hf_model = PeftModel.from_pretrained(self.hf_model, lora_adapter).to(self.device).eval()

    def chat_generate(self, conversations, *, temperature, top_p, max_tokens, seed=None):
        torch = self.torch
        if seed is not None:
            torch.manual_seed(int(seed))
        results: List[GenOutput] = [None] * len(conversations)  # type: ignore[list-item]
        limit = (self.max_model_len or 10**9) - int(max_tokens)
        pending = []
        for i, conv in enumerate(conversations):
            ids = render_chat(self.tokenizer, conv)
            if len(ids) > limit:
                results[i] = GenOutput("", "prompt_too_long", len(ids), 0)
            else:
                pending.append((i, ids))
        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(self.tokenizer.eos_token_id)
        gen_cfg_eos = getattr(self.hf_model.generation_config, "eos_token_id", None)
        if isinstance(gen_cfg_eos, int):
            eos_ids.add(gen_cfg_eos)
        elif isinstance(gen_cfg_eos, (list, tuple)):
            eos_ids.update(gen_cfg_eos)
        for s in range(0, len(pending), self.batch_size):
            chunk = pending[s: s + self.batch_size]
            maxlen = max(len(ids) for _, ids in chunk)
            pad = self.tokenizer.pad_token_id
            input_ids = torch.tensor([[pad] * (maxlen - len(ids)) + ids for _, ids in chunk], device=self.device)
            attn = (input_ids != pad).long()
            # left padding: make sure real pad==eos tokens at the end are still attended
            for r, (_, ids) in enumerate(chunk):
                attn[r, maxlen - len(ids):] = 1
            gen_kwargs = dict(max_new_tokens=int(max_tokens), pad_token_id=pad)
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
            else:
                gen_kwargs.update(do_sample=False)
            with torch.no_grad():
                out = self.hf_model.generate(input_ids=input_ids, attention_mask=attn, **gen_kwargs)
            for r, (i, ids) in enumerate(chunk):
                gen = out[r, maxlen:].tolist()
                # cut at first eos
                cut = len(gen)
                for j, t in enumerate(gen):
                    if t in eos_ids:
                        cut = j
                        break
                finished = cut < len(gen)
                gen = gen[:cut]
                # drop trailing pads
                while gen and gen[-1] == pad and pad not in eos_ids:
                    gen.pop()
                text = self.tokenizer.decode(gen, skip_special_tokens=True)
                results[i] = GenOutput(text, "stop" if finished or len(gen) < int(max_tokens) else "length",
                                       len(ids), len(gen))
        return results


class MockBackend(BaseBackend):
    """No model at all - emits plausible-looking replies for offline pipeline tests.

    Roughly: 70% well-formed new examples, 10% near-copies of a demo (to exercise
    the ROUGE-L filter), 10% blacklisted / too-short instructions, 10% malformed.
    For IFEval prompts it returns a short canned answer.
    """

    name = "mock"
    _TOPICS = ["volcanoes", "sourdough bread", "chess openings", "the water cycle", "jazz history",
               "electric cars", "coral reefs", "ancient Rome", "sleep hygiene", "compound interest",
               "the moon landing", "honeybees", "public libraries", "marathon training", "origami",
               "black holes", "tea ceremonies", "recycling", "the printing press", "urban gardening"]

    def __init__(self, model: str, seed: int = 0, max_model_len: Optional[int] = None, **kw):
        super().__init__(model, seed, max_model_len)
        import random
        self._rng = random.Random(seed)
        self.tokenizer = None

    def _new_example(self, category: str, rng, n: int) -> str:
        t = rng.choice(self._TOPICS)
        t2 = rng.choice(self._TOPICS)
        k = rng.randint(1000, 9999)
        if category in ("closed_qa", "information_extraction", "summarization"):
            inp = (f"{t.capitalize()} have been studied for {k % 400 + 20} years. Researchers in {t2} note "
                   f"three main effects: cost, scale and timing. The most cited figure is {k}.")
        else:
            inp = NOINPUT
        verbs = ["Explain", "Describe", "List three facts about", "Compare", "Write a short note on",
                 "Give an overview of", "Summarize the key ideas behind", "What are the main causes of"]
        inst = f"{rng.choice(verbs)} {t} in the context of {t2} (variant {k})?"
        out = (f"Here is a concise answer about {t} and {t2}. First, {t} matters because of scale. "
               f"Second, {t2} adds context. Finally, the number {k} is often quoted. ")
        out += " ".join(f"Point {i+1} about {t}." for i in range(rng.randint(1, 4)))
        return f"Instruction: {inst}\nInput: {inp}\nOutput: {out}"

    def chat_generate(self, conversations, *, temperature, top_p, max_tokens, seed=None):
        import random
        import re
        rng = random.Random((seed if seed is not None else self.seed) * 31 + len(conversations))
        outs = []
        for conv in conversations:
            user = conv[-1]["content"]
            if "Instruction:" not in user:  # an IFEval-style prompt
                outs.append(GenOutput("Sure. Here is my answer.\n\n* point one\n* point two\n\nP.S. done.", "stop", 50, 20))
                continue
            if "Provide a correct, complete, and helpful final answer" in user:
                outs.append(GenOutput("This is a concise, self-contained answer to the requested task.", "stop", 50, 12))
                continue
            m = re.search(r'category "([^"]+)"', user)
            category = m.group(1) if m else "open_qa"
            demos = re.findall(r"Instruction: (.*?)\nInput: (.*?)\nOutput: (.*?)(?=\n\nExample|\n\nNow write)", user, re.S)
            r = rng.random()
            if r < 0.70:
                txt = self._new_example(category, rng, len(demos))
            elif r < 0.80 and demos:  # near-duplicate of a demo -> ROUGE-L rejection
                d = rng.choice(demos)
                txt = f"Instruction: {d[0]}\nInput: {d[1]}\nOutput: {d[2]}"
            elif r < 0.90:  # heuristic rejections
                txt = rng.choice([
                    "Instruction: Draw a picture of a cat.\nInput: <noinput>\nOutput: I cannot draw.",
                    "Instruction: Hi there.\nInput: <noinput>\nOutput: Hello!",
                    "Instruction: Look at the attached image and describe the graph.\nInput: <noinput>\nOutput: n/a",
                ])
            else:  # malformed
                txt = rng.choice(["Sure! Here is an example:\nSomething without the right fields.",
                                  "Instruction: Only an instruction and nothing else", ""])
            outs.append(GenOutput(txt, "stop", 500, len(txt.split())))
        return outs


def make_backend(name: str, model: str, **kw) -> BaseBackend:
    name = (name or "vllm").lower()
    if name == "vllm":
        try:
            return VLLMBackend(model, **kw)
        except ImportError as e:
            raise ImportError("vLLM is not installed. `pip install vllm` or use --backend hf") from e
    if name == "hf":
        return HFBackend(model, **kw)
    if name == "mock":
        return MockBackend(model, **kw)
    raise ValueError(f"unknown backend {name}")
