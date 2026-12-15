#!/usr/bin/env python3
"""Démonstration Gradio : prompt, intensité LoRA, comparaison avant/après.

Usage
-----
  python demo/app.py --lora runs/lora-zellige_r8_s1000_lr0.0001
  python demo/app.py --lora runs/... --share        # lien public (Colab)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import get_nested, load_config, pick_device, resolve_dtype  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--lora", required=True, help="Dossier de l'adaptateur entraîné")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    cfg = load_config(args.config)
    token = get_nested(cfg, "project.concept_token", "zlg style")
    domain = get_nested(cfg, "project.domain", "pattern")
    resolution = int(get_nested(cfg, "model.resolution", 512))

    import gradio as gr
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    device = pick_device()
    dtype = resolve_dtype(get_nested(cfg, "train.mixed_precision", "fp16"), device)
    pipe = StableDiffusionPipeline.from_pretrained(
        get_nested(cfg, "model.base"), torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    pipe.load_lora_weights(args.lora)

    def render(prompt: str, scale: float, steps: int, guidance: float, seed: int, compare: bool):
        if not prompt.strip():
            raise gr.Error("Saisir un prompt.")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        with_lora = pipe(prompt, num_inference_steps=int(steps), guidance_scale=guidance,
                         height=resolution, width=resolution, generator=generator,
                         cross_attention_kwargs={"scale": float(scale)}).images[0]
        if not compare:
            return [(with_lora, f"LoRA {scale:.2f}")]
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        without = pipe(prompt, num_inference_steps=int(steps), guidance_scale=guidance,
                       height=resolution, width=resolution, generator=generator,
                       cross_attention_kwargs={"scale": 0.0}).images[0]
        return [(without, "modèle de base"), (with_lora, f"LoRA {scale:.2f}")]

    with gr.Blocks(title="Zellige-LoRA") as demo:
        gr.Markdown(
            f"# Zellige-LoRA\n"
            f"Modèle spécialisé sur : **{domain}**. "
            f"Le token déclencheur est **`{token}`** — l'inclure dans le prompt pour activer le style.\n\n"
            "Images générées par IA, à partir d'un jeu d'images sous licence libre."
        )
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(label="Prompt", lines=2,
                                    value=f"a photo of a {token} tiled wall, geometric star pattern, blue and white")
                scale = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Intensité de la LoRA")
                with gr.Row():
                    steps = gr.Slider(10, 50, value=30, step=1, label="Pas de débruitage")
                    guidance = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance")
                with gr.Row():
                    seed = gr.Number(value=10, precision=0, label="Graine")
                    compare = gr.Checkbox(value=True, label="Comparer avant / après")
                run = gr.Button("Générer", variant="primary")
            with gr.Column(scale=3):
                gallery = gr.Gallery(label="Résultat", columns=2, height=520)
        run.click(render, [prompt, scale, steps, guidance, seed, compare], gallery)
        gr.Examples(
            [[f"a photo of a {token} tiled wall, geometric star pattern, blue and white", 0.8],
             [f"a {token} tiled fountain in a sunny courtyard with a palm tree", 0.8],
             [f"a {token} pattern on a modern coffee mug, product photo, white background", 0.6],
             ["a photo of a tiled wall, geometric pattern", 0.0]],
            [prompt, scale],
        )

    demo.launch(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
