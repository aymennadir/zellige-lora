#!/usr/bin/env python3
"""Évaluation chiffrée d'une LoRA : respect du texte, coût, surapprentissage.

Mesures produites
-----------------
clip_score        similarité CLIP image/prompt — respect du texte (plus haut = mieux).
style_similarity  similarité CLIP entre l'image générée et le centroïde du jeu
                  d'entraînement — « à quel point le style est attrapé ».
nn_train_sim      similarité CLIP maximale avec UNE image d'entraînement — au-delà
                  de ~0,95 l'image est une quasi-copie : signal de surapprentissage.
nn_holdout_sim    même mesure sur les images réservées : un écart important avec
                  nn_train_sim trahit la mémorisation plutôt que l'apprentissage du style.
diversity         1 - similarité moyenne entre images d'un même prompt (effondrement
                  des modes si proche de 0).
coût              durée totale, s/pas, pic de VRAM, nombre de paramètres entraînables,
                  relus depuis runs/<nom>/train_log.json.

Usage
-----
  python src/evaluate.py --results results/lora-zellige_r8_s1000_lr0.0001
  python src/evaluate.py --results results/run_a results/run_b --compare
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, base_argparser, get_nested, load_config, pick_device, read_jsonl, write_json,
)


def load_clip(cfg: dict, device: str):
    import open_clip

    model_name = get_nested(cfg, "eval.clip_model", "ViT-B-32")
    pretrained = get_nested(cfg, "eval.clip_pretrained", "laion2b_s34b_b79k")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    return model.to(device).eval(), preprocess, tokenizer


def embed_images(model, preprocess, paths: list[Path], device: str):
    import torch
    from PIL import Image

    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = torch.stack([
                preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 16]
            ]).to(device)
            feats = model.encode_image(batch)
            out.append(feats / feats.norm(dim=-1, keepdim=True))
    return torch.cat(out) if out else torch.empty(0)


def embed_texts(model, tokenizer, texts: list[str], device: str):
    import torch

    with torch.no_grad():
        feats = model.encode_text(tokenizer(texts).to(device))
    return feats / feats.norm(dim=-1, keepdim=True)


def evaluate_run(results_dir: Path, cfg: dict, model, preprocess, tokenizer, device: str) -> dict:
    import torch

    manifest_path = results_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} absent : lancer d'abord src/generate.py.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest["images"]
    token = str(get_nested(cfg, "project.concept_token", "zlg style")).lower()

    # Références : images d'entraînement et images réservées.
    proc_dir = ROOT / get_nested(cfg, "data.processed_dir")
    train_paths = [proc_dir / r["file_name"] for r in read_jsonl(ROOT / get_nested(cfg, "data.metadata"))]
    holdout_file = ROOT / get_nested(cfg, "data.holdout_metadata")
    holdout_paths = ([proc_dir / r["file_name"] for r in read_jsonl(holdout_file)]
                     if holdout_file.exists() else [])
    train_emb = embed_images(model, preprocess, [p for p in train_paths if p.exists()], device)
    hold_emb = embed_images(model, preprocess, [p for p in holdout_paths if p.exists()], device)
    centroid = train_emb.mean(0, keepdim=True)
    centroid = centroid / centroid.norm(dim=-1, keepdim=True)

    gen_paths = [results_dir / rec["file"] for rec in images]
    gen_emb = embed_images(model, preprocess, gen_paths, device)
    prompts = sorted({rec["prompt"] for rec in images})
    text_emb = {p: e for p, e in zip(prompts, embed_texts(model, tokenizer, prompts, device))}

    per_image = []
    for idx, rec in enumerate(images):
        emb = gen_emb[idx]
        clip_score = float(emb @ text_emb[rec["prompt"]])
        nn_train = float((train_emb @ emb).max()) if len(train_emb) else None
        nn_hold = float((hold_emb @ emb).max()) if len(hold_emb) else None
        per_image.append({
            **rec,
            "clip_score": round(clip_score, 4),
            "style_similarity": round(float(centroid @ emb), 4),
            "nn_train_sim": round(nn_train, 4) if nn_train is not None else None,
            "nn_holdout_sim": round(nn_hold, 4) if nn_hold is not None else None,
            "has_token": token in rec["prompt"].lower(),
        })

    # Agrégats par intensité LoRA, en séparant les prompts de contrôle (sans token).
    by_scale: dict[str, dict] = {}
    for scale in sorted({rec["lora_scale"] for rec in images}):
        subset = [r for r in per_image if r["lora_scale"] == scale]
        with_token = [r for r in subset if r["has_token"]]
        without = [r for r in subset if not r["has_token"]]

        diversities = []
        for prompt_idx in sorted({r["prompt_index"] for r in subset}):
            idxs = [i for i, r in enumerate(per_image)
                    if r["lora_scale"] == scale and r["prompt_index"] == prompt_idx]
            if len(idxs) < 2:
                continue
            sub = gen_emb[idxs]
            sim = sub @ sub.T
            n = len(idxs)
            off_diag = (sim.sum() - sim.diag().sum()) / (n * (n - 1))
            diversities.append(1.0 - float(off_diag))

        by_scale[f"{scale:.2f}"] = {
            "n_images": len(subset),
            "clip_score": mean([r["clip_score"] for r in subset]),
            "clip_score_token_prompts": mean([r["clip_score"] for r in with_token]),
            "clip_score_control_prompts": mean([r["clip_score"] for r in without]),
            "style_similarity": mean([r["style_similarity"] for r in with_token]),
            "style_similarity_control": mean([r["style_similarity"] for r in without]),
            "nn_train_sim_mean": mean([r["nn_train_sim"] for r in subset if r["nn_train_sim"] is not None]),
            "nn_train_sim_max": safe_max([r["nn_train_sim"] for r in subset if r["nn_train_sim"] is not None]),
            "nn_holdout_sim_mean": mean([r["nn_holdout_sim"] for r in subset if r["nn_holdout_sim"] is not None]),
            "diversity": mean(diversities),
            "n_quasi_copies": sum(1 for r in subset if (r["nn_train_sim"] or 0) >= 0.95),
        }

    cost = {}
    lora_dir = manifest.get("lora")
    if lora_dir:
        log_path = Path(lora_dir) / "train_log.json"
        if not log_path.is_absolute():
            log_path = ROOT / log_path
        if log_path.exists():
            log = json.loads(log_path.read_text(encoding="utf-8"))
            cost = {
                "rank": get_nested(log.get("config", {}), "train.rank"),
                "max_steps": get_nested(log.get("config", {}), "train.max_steps"),
                "trainable_params": log.get("trainable_params"),
                "total_minutes": round((log.get("total_seconds") or 0) / 60, 2),
                "seconds_per_step": log.get("seconds_per_step"),
                "peak_vram_gb": log.get("peak_vram_gb"),
                "final_loss": log.get("final_loss"),
                "n_images": log.get("n_images"),
            }

    return {"run": manifest.get("run"), "lora": lora_dir, "cost": cost,
            "by_scale": by_scale, "per_image": per_image}


def mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def safe_max(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(max(vals), 4) if vals else None


def markdown_table(reports: list[dict]) -> str:
    head = ("| run | rang | pas | scale | CLIP (prompt) | style | CLIP contrôle | "
            "NN train (moy/max) | diversité | quasi-copies | min | VRAM Go |")
    sep = "|" + "---|" * 12
    lines = [head, sep]
    for rep in reports:
        cost = rep.get("cost", {})
        for scale, m in rep["by_scale"].items():
            lines.append(
                f"| {rep['run']} | {cost.get('rank', '-')} | {cost.get('max_steps', '-')} | {scale} | "
                f"{fmt(m['clip_score_token_prompts'])} | {fmt(m['style_similarity'])} | "
                f"{fmt(m['clip_score_control_prompts'])} | "
                f"{fmt(m['nn_train_sim_mean'])} / {fmt(m['nn_train_sim_max'])} | "
                f"{fmt(m['diversity'])} | {m['n_quasi_copies']} | "
                f"{cost.get('total_minutes', '-')} | {cost.get('peak_vram_gb', '-')} |"
            )
    return "\n".join(lines)


def fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def plot_reports(reports: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for rep in reports:
        scales = sorted(float(s) for s in rep["by_scale"])
        keys = [f"{s:.2f}" for s in scales]
        label = rep["run"]
        axes[0].plot(scales, [rep["by_scale"][k]["clip_score_token_prompts"] for k in keys], "o-", label=label)
        axes[1].plot(scales, [rep["by_scale"][k]["style_similarity"] for k in keys], "o-", label=label)
        axes[2].plot(scales, [rep["by_scale"][k]["nn_train_sim_max"] for k in keys], "o-", label=label)
    axes[2].axhline(0.95, color="crimson", ls="--", lw=1, label="seuil quasi-copie")
    for ax, title, ylabel in zip(
        axes,
        ["Respect du texte", "Capture du style", "Risque de mémorisation"],
        ["CLIP score (prompt)", "similarité au centroïde", "NN train sim (max)"],
    ):
        ax.set_title(title)
        ax.set_xlabel("intensité LoRA")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    print(f"Figure : {out_path}")


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--results", nargs="+", required=True, help="Un ou plusieurs dossiers results/<run>")
    ap.add_argument("--compare", action="store_true", help="Écrit un tableau comparatif global")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = pick_device()
    print(f"CLIP sur {device}…")
    model, preprocess, tokenizer = load_clip(cfg, device)

    reports = []
    for raw in args.results:
        results_dir = Path(raw)
        if not results_dir.is_absolute():
            results_dir = ROOT / results_dir
        print(f"\nÉvaluation de {results_dir.name}")
        report = evaluate_run(results_dir, cfg, model, preprocess, tokenizer, device)
        write_json(results_dir / "metrics.json", report)
        (results_dir / "metrics.md").write_text(markdown_table([report]), encoding="utf-8")
        reports.append(report)
        for scale, m in report["by_scale"].items():
            print(f"  scale {scale} : CLIP {fmt(m['clip_score_token_prompts'])} | "
                  f"style {fmt(m['style_similarity'])} | NN max {fmt(m['nn_train_sim_max'])} | "
                  f"diversité {fmt(m['diversity'])} | quasi-copies {m['n_quasi_copies']}")

    res_root = ROOT / get_nested(cfg, "eval.results_dir", "results")
    if args.compare or len(reports) > 1:
        table = markdown_table(reports)
        (res_root / "comparison.md").write_text(table, encoding="utf-8")
        write_json(res_root / "comparison.json", [{k: r[k] for k in ("run", "cost", "by_scale")} for r in reports])
        plot_reports(reports, res_root / "comparison.png")
        print(f"\nTableau comparatif : {res_root / 'comparison.md'}")
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
