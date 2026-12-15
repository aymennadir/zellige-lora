#!/usr/bin/env python3
"""Génération d'images avec ou sans LoRA, à graines fixées pour comparaison avant/après.

Usage
-----
  python src/generate.py --lora runs/lora-zellige_r8_s1000_lr0.0001
  python src/generate.py --lora runs/... --scales 0.0 0.4 0.8 1.2   # effet de l'intensité
  python src/generate.py --baseline                                  # modèle de base seul

Sorties : results/<run>/images/*.png, grilles de comparaison, manifest.json
(prompt, graine, intensité pour chaque image) consommé par src/evaluate.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, base_argparser, expand_prompts, get_nested, load_config, pick_device,
    resolve_dtype, seed_everything, write_json,
)


def make_grid(paths: list[Path], cols: int, out_path: Path, labels: list[str] | None = None) -> None:
    from PIL import Image, ImageDraw

    if not paths:
        return
    thumbs = [Image.open(p).convert("RGB") for p in paths]
    w, h = thumbs[0].size
    pad, header = 8, 28 if labels else 0
    rows = (len(thumbs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad,
                               rows * (h + header) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + header + pad)
        if labels:
            draw.text((x + 2, y + 6), labels[idx][:60], fill="black")
        canvas.paste(thumb, (x, y + header))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--lora", default=None, help="Dossier de l'adaptateur (runs/<nom>)")
    ap.add_argument("--baseline", action="store_true", help="Génère aussi (ou seulement) sans LoRA")
    ap.add_argument("--scales", nargs="*", type=float, default=None,
                    help="Intensités LoRA à comparer (défaut : generate.lora_scale)")
    ap.add_argument("--out", default=None, help="Dossier de sortie (défaut : results/<nom du run>)")
    ap.add_argument("--steps", type=int, default=None, help="Pas de débruitage")
    args = ap.parse_args()

    if not args.lora and not args.baseline:
        print("Préciser --lora <dossier> et/ou --baseline.", file=sys.stderr)
        return 1

    cfg = load_config(args.config, args.overrides)
    seed_everything(int(get_nested(cfg, "project.seed", 1234)))

    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    device = pick_device()
    dtype = resolve_dtype(get_nested(cfg, "train.mixed_precision", "fp16"), device)
    base = get_nested(cfg, "model.base")
    token = get_nested(cfg, "project.concept_token", "zlg style")
    prompts = expand_prompts(ROOT / get_nested(cfg, "generate.prompts_file"), token)
    seeds = list(get_nested(cfg, "generate.seeds", [10, 11, 12, 13]))
    n_per_prompt = int(get_nested(cfg, "generate.images_per_prompt", 4))
    seeds = (seeds * n_per_prompt)[:n_per_prompt]
    gs = float(get_nested(cfg, "generate.guidance_scale", 7.5))
    steps = args.steps or int(get_nested(cfg, "generate.num_inference_steps", 30))
    resolution = int(get_nested(cfg, "model.resolution", 512))

    run_label = Path(args.lora).name if args.lora else "baseline"
    out_dir = Path(args.out) if args.out else ROOT / get_nested(cfg, "eval.results_dir", "results") / run_label
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"Chargement de {base} sur {device} ({dtype})…")
    pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    if device == "cuda":
        pipe.enable_vae_slicing()

    scales: list[float] = []
    if args.baseline or not args.lora:
        scales.append(0.0)      # 0.0 = modèle de base, LoRA neutralisée
    if args.lora:
        pipe.load_lora_weights(args.lora)
        scales += args.scales if args.scales is not None else [float(get_nested(cfg, "generate.lora_scale", 0.8))]
    scales = sorted(set(scales))

    manifest: list[dict] = []
    for prompt_idx, prompt in enumerate(prompts):
        for scale in scales:
            paths, labels = [], []
            for seed in seeds:
                generator = torch.Generator(device="cpu").manual_seed(int(seed))
                image = pipe(
                    prompt, num_inference_steps=steps, guidance_scale=gs,
                    height=resolution, width=resolution, generator=generator,
                    cross_attention_kwargs={"scale": scale} if args.lora else None,
                ).images[0]
                fname = f"p{prompt_idx:02d}_s{seed}_sc{scale:.2f}.png".replace(".", "_", 1)
                path = img_dir / fname
                image.save(path)
                paths.append(path)
                labels.append(f"seed {seed}")
                manifest.append({"file": f"images/{path.name}", "prompt": prompt,
                                 "prompt_index": prompt_idx, "seed": int(seed),
                                 "lora_scale": scale, "run": run_label,
                                 "guidance_scale": gs, "steps": steps})
            make_grid(paths, min(4, len(paths)), out_dir / f"grid_p{prompt_idx:02d}_sc{scale:.2f}.png", labels)
            print(f"  prompt {prompt_idx} (scale {scale:.2f}) : {len(paths)} images — {prompt[:60]}")

    # Grille avant/après : même prompt, même graine, intensités croissantes.
    if len(scales) > 1:
        for prompt_idx in range(len(prompts)):
            row = [img_dir / f"p{prompt_idx:02d}_s{seeds[0]}_sc{s:.2f}.png".replace(".", "_", 1) for s in scales]
            row = [p for p in row if p.exists()]
            make_grid(row, len(row), out_dir / f"compare_p{prompt_idx:02d}.png",
                      [f"scale {s:.2f}" for s in scales])

    write_json(out_dir / "manifest.json", {"run": run_label, "lora": args.lora,
                                           "scales": scales, "prompts": prompts,
                                           "images": manifest})
    print(f"\n{len(manifest)} images dans {out_dir}")
    print(f"Évaluation : python src/evaluate.py --results {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
