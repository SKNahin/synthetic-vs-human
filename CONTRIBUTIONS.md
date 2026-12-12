# Contributions and provenance

This repository was written for this project. It does not fork an existing training codebase. The table lists every
component, where it came from, and what we changed. Third-party libraries (PyTorch, Hugging Face Transformers, PEFT,
vLLM, datasets, rouge-score, NLTK) are used through their public APIs, without modification, at the versions in
`requirements.txt`.

| Component | Origin | What we changed |
| --- | --- | --- |
| IFEval instruction checkers (`third_party/instruction_following_eval/`, fetched by `scripts/fetch_official_ifeval.sh`) | [google-research/google-research](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) @ commit `e6890f8` (Apache-2.0) | Unmodified. Downloaded at setup time, not committed. |
| IFEval scoring wrapper (`synthhuman/ifeval_scoring.py`) | Ours. Calls the official checkers (falls back to the copy in `lm-evaluation-harness`) | Strict/loose prompt- and instruction-level accuracy, per-group breakdown, mean ± std over sampling trials |
| Self-Instruct filters (`synthhuman/text_filters.py`) | Our reimplementation of the heuristics in `self_instruct/bootstrap_instructions.py` from [yizhongw/self-instruct](https://github.com/yizhongw/self-instruct) (Wang et al., 2023) | Same thresholds (4–150 words, keyword blacklist, ROUGE-L > 0.7). New: incremental exact ROUGE-L de-duplicator, so filtering thousands of candidates stays fast |
| Two-stage synthetic generation (`synthhuman/prompts.py`, `synthhuman/generation.py`, `scripts/02_generate_synthetic.py`) | Ours; idea from Self-Instruct | Category-stratified prompts with 4 instruction-only human seed demos, a separate answer stage, a quota loop until 2,000 valid pairs per generator, vLLM and plain-HF backends behind one API |
| Data preparation (`scripts/01_prepare_data.py`) | Ours | Stratified Dolly-15K split into seeds / 2,000 human training examples / 15% spare pool (disjoint) |
| Contamination check (`scripts/03_contamination_check.py`) | Ours; the 13-gram overlap rule follows GPT-3 (Brown et al., 2020) | Exact / 13-gram / ROUGE-L ≥ 0.7 matching against all 541 IFEval prompts, size-preserving replacement from the spare pool |
| LoRA fine-tuning (`scripts/06_finetune.py`, `synthhuman/chat_format.py`) | Ours, on top of HF `Trainer` + PEFT | Chat-template tokenisation with loss on assistant tokens only; identical hyperparameters for every data condition |
| SQuAD v2 scoring (`scripts/07_eval_squad.py`, `synthhuman/squad_eval.py`) | Ours; answer normalisation follows the official SQuAD v2 evaluation script | Fixed 1,000-example answerable subset (seed 2027), EM and token F1 over 3 sampling trials |
| Run manifest, aggregation, hypothesis tests (`scripts/05_*.py`, `scripts/08_*.py`, `scripts/09_*.py`) | Ours | 4×4 generator–target matrix, H1/H2 decision rules, contamination and mixture tables, figures |
| vLLM B200 workaround (`sitecustomize.py`) | Ours | Disables vLLM 0.12's PDL LoRA kernels on SM100 GPUs |
| Tests (`tests/`, `smoke_test.sh`) | Ours | Unit tests, tiny-model offline smoke test, single-GPU smoke config |

## Data and models (used unmodified, downloaded by the scripts)

| Asset | Source | License |
| --- | --- | --- |
| Dolly-15K | `databricks/databricks-dolly-15k` | CC BY-SA 3.0 |
| IFEval prompts | `google/IFEval` | Apache-2.0 |
| SQuAD v2 | `rajpurkar/squad_v2` | CC BY-SA 4.0 |
| Qwen2.5-3B/7B-Instruct | `Qwen/…` on the Hugging Face Hub | Qwen license terms (see model cards) |
| Llama-3.2-3B / Llama-3.1-8B-Instruct | `meta-llama/…` on the Hugging Face Hub | Llama 3.x Community License |
