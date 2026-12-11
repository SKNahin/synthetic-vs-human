"""Experiment configuration (YAML) with light validation and derived helpers."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    family: str
    size_b: float

    @property
    def is_large(self) -> bool:  # set by Config after load
        return getattr(self, "_is_large", False)


class Config:
    """Thin wrapper around the YAML dict with attribute-style helpers."""

    def __init__(self, raw: Dict[str, Any], path: str | None = None):
        self.raw = raw
        self.path = path
        self._validate()
        thr = float(self.training.get("large_model_threshold_b", 5))
        self.models: Dict[str, ModelSpec] = {}
        for key, m in raw["models"].items():
            spec = ModelSpec(key=key, hf_id=m["hf_id"], family=m["family"], size_b=float(m["size_b"]))
            spec._is_large = spec.size_b > thr  # type: ignore[attr-defined]
            self.models[key] = spec

    # ------------------------------------------------------------------ sections
    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def extra_seeds(self) -> List[int]:
        return [int(s) for s in (self.raw.get("extra_seeds") or [])]

    @property
    def all_seeds(self) -> List[int]:
        return [self.seed] + self.extra_seeds

    @property
    def data(self) -> Dict[str, Any]:
        return self.raw["data"]

    @property
    def generation(self) -> Dict[str, Any]:
        return self.raw["generation"]

    @property
    def training(self) -> Dict[str, Any]:
        return self.raw["training"]

    @property
    def evaluation(self) -> Dict[str, Any]:
        return self.raw["evaluation"]

    @property
    def contamination(self) -> Dict[str, Any]:
        return self.raw["contamination"]

    @property
    def experiments(self) -> Dict[str, Any]:
        return self.raw["experiments"]

    @property
    def generators(self) -> List[str]:
        return list(self.raw["generators"])

    @property
    def targets(self) -> List[str]:
        return list(self.raw["targets"])

    # ------------------------------------------------------------------ paths
    def _p(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def data_dir(self) -> Path:
        return self._p("data_dir")

    @property
    def runs_dir(self) -> Path:
        return self._p("runs_dir")

    @property
    def results_dir(self) -> Path:
        return self._p("results_dir")

    # derived data locations -------------------------------------------------
    @property
    def dolly_dir(self) -> Path:
        return self.data_dir / "dolly"

    @property
    def ifeval_path(self) -> Path:
        return self.data_dir / "ifeval" / "input_data.jsonl"

    @property
    def seeds_path(self) -> Path:
        return self.dolly_dir / "seeds.jsonl"

    @property
    def human_path(self) -> Path:
        return self.dolly_dir / f"human_{self.data['n_human']}.jsonl"

    @property
    def human_spare_path(self) -> Path:
        return self.dolly_dir / "human_spare.jsonl"

    def synthetic_dir(self, gen_key: str) -> Path:
        return self.data_dir / "synthetic" / gen_key

    def synthetic_path(self, gen_key: str) -> Path:
        return self.synthetic_dir(gen_key) / f"synthetic_{self.data['n_synthetic']}.jsonl"

    def synthetic_spare_path(self, gen_key: str) -> Path:
        return self.synthetic_dir(gen_key) / "spare.jsonl"

    @property
    def clean_dir(self) -> Path:
        return self.data_dir / "clean"

    @property
    def mixtures_dir(self) -> Path:
        return self.data_dir / "mixtures"

    @property
    def manifest_path(self) -> Path:
        return self.results_dir / "run_manifest.jsonl"

    @property
    def eval_dir(self) -> Path:
        return self.results_dir / "eval"

    @property
    def squad_dir(self) -> Path:
        return self.results_dir / "squad_v2"

    # dataset keys used in run ids ---------------------------------------------
    def dataset_path(self, data_key: str) -> Path:
        """Map a dataset key (human, syn-qwen3b, human-clean, mix-qwen3b-50 ...) to a file."""
        if data_key == "human":
            return self.human_path
        if data_key.startswith("syn-") and not data_key.endswith("-clean"):
            return self.synthetic_path(data_key[len("syn-"):])
        if data_key.endswith("-clean"):
            return self.clean_dir / f"{data_key}.jsonl"
        if data_key.startswith("mix-"):
            return self.mixtures_dir / f"{data_key}.jsonl"
        raise KeyError(f"unknown dataset key: {data_key}")

    # ------------------------------------------------------------------ misc
    def same_family(self, a: str, b: str) -> bool:
        return self.models[a].family == self.models[b].family

    def key_conditions(self, target: str) -> List[str]:
        """Dataset keys forming the 'key conditions' for a target (used by the
        contamination ablation and the multi-seed repeats)."""
        mode = self.experiments.get("key_conditions", "same_family_plus_human")
        if mode == "same_family_plus_human":
            gens = [g for g in self.generators if self.same_family(g, target)]
            return ["human"] + [f"syn-{g}" for g in gens]
        if mode == "all":
            return ["human"] + [f"syn-{g}" for g in self.generators]
        if mode == "self_plus_human":
            return ["human"] + ([f"syn-{target}"] if target in self.generators else [])
        raise ValueError(f"unknown key_conditions mode: {mode}")

    def _validate(self):
        req = ["name", "seed", "paths", "models", "generators", "targets", "data",
               "generation", "training", "evaluation", "contamination", "experiments"]
        missing = [k for k in req if k not in self.raw]
        if missing:
            raise ValueError(f"config missing keys: {missing}")
        for g in self.raw["generators"] + self.raw["targets"]:
            if g not in self.raw["models"]:
                raise ValueError(f"model key '{g}' not in models registry")
        for t in (self.raw["experiments"].get("mixtures") or {}).get("targets", []):
            if t not in self.raw["targets"]:
                raise ValueError(f"mixture target '{t}' must also be a fine-tuning target")
            if t not in self.raw["generators"]:
                raise ValueError(f"mixture target '{t}' must also be a generator (uses its own synthetic data)")


def load_config(path: str | os.PathLike) -> Config:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(raw, str(path))
