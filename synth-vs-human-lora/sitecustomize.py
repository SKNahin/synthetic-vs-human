"""Temporary vLLM 0.12 LoRA compatibility patch for B200 (SM100) GPUs.

Python imports ``sitecustomize`` automatically when this repository is on
``PYTHONPATH``.  vLLM starts an EngineCore in a new Python process, so a patch
made only by the controller is not inherited there.  Applying it at Python
startup makes the workaround effective in both processes.

vLLM 0.12 enables programmatic dependent launch (PDL) for its LoRA Triton
kernels on every SM90+ device.  That compilation path fails on Blackwell
(SM100/B200) with Triton 3.5.  PDL is only an optimization; disabling it on
SM100 preserves correct LoRA inference.  Remove this file once the installed
vLLM release fixes the upstream issue.
"""
from __future__ import annotations

import functools


def _patch_vllm_lora_pdl() -> None:
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            return
        from vllm.lora.ops.triton_ops import utils

        original_supports_pdl = utils.supports_pdl

        @functools.lru_cache
        def supports_pdl_without_blackwell(device=None):
            if torch.cuda.get_device_capability(device)[0] >= 10:
                return False
            return original_supports_pdl(device)

        utils.supports_pdl = supports_pdl_without_blackwell
    except Exception:
        # Never make ordinary Python startup fail because vLLM is unavailable.
        pass


_patch_vllm_lora_pdl()
