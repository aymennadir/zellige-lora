"""Utilitaires partagés : configuration, graines, device, journalisation."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Charge un YAML et applique des surcharges `cle.sous_cle=valeur`."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Surcharge invalide : {item!r} (format attendu cle.sous_cle=valeur)")
        set_nested(cfg, key.strip(), parse_scalar(raw.strip()))
    return cfg


def parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def get_nested(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_nested(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(mixed_precision: str, device: str):
    """fp16 n'est fiable que sur CUDA ; ailleurs on retombe en fp32."""
    import torch

    if device != "cuda":
        return torch.float32
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mixed_precision, torch.float32)


def run_name(cfg: dict) -> str:
    return (
        f"{get_nested(cfg, 'project.name', 'run')}"
        f"_r{get_nested(cfg, 'train.rank')}"
        f"_s{get_nested(cfg, 'train.max_steps')}"
        f"_lr{get_nested(cfg, 'train.learning_rate')}"
    )


def expand_prompts(prompts_file: str | Path, token: str) -> list[str]:
    """Lit le fichier de prompts en ignorant commentaires et lignes vides."""
    lines = Path(prompts_file).read_text(encoding="utf-8").splitlines()
    return [ln.strip().replace("{TOKEN}", token) for ln in lines if ln.strip() and not ln.startswith("#")]


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def base_argparser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--set", nargs="*", default=[], dest="overrides",
                    help="Surcharges : --set train.rank=16 train.max_steps=1500")
    return ap


def rel(path: str | Path) -> str:
    """Chemin relatif au dépôt pour l'affichage, sans échouer hors du dépôt."""
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
