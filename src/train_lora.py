#!/usr/bin/env python3
"""Entraînement d'une LoRA texte-image sur Stable Diffusion (diffusers + peft).

Seules les matrices LoRA de l'UNet sont entraînées : VAE et text encoder restent
figés. Sur SD 1.5 en 512x512, fp16 et gradient checkpointing, l'empreinte reste
largement sous les 12 Go de VRAM imposés.

Usage
-----
  python src/train_lora.py
  python src/train_lora.py --set train.rank=16 train.max_steps=2000
  python src/train_lora.py --name essai_rapide --set train.max_steps=200

Sorties (dans runs/<nom_du_run>/) : adaptateur LoRA au format diffusers,
config.yaml figée, train_log.json (pertes, durée, pic de VRAM).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, base_argparser, get_nested, load_config, read_jsonl, resolve_dtype,
    run_name, seed_everything, write_json,
)


def build_dataloader(cfg: dict, tokenizer, resolution: int, batch_size: int):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    proc_dir = ROOT / get_nested(cfg, "data.processed_dir")
    rows = read_jsonl(ROOT / get_nested(cfg, "data.metadata"))
    if not rows:
        raise SystemExit("metadata.jsonl est vide : lancer src/prepare_dataset.py.")

    tf = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution),
        *([transforms.RandomHorizontalFlip()] if get_nested(cfg, "data.random_flip", True) else []),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),   # VAE SD attend des valeurs dans [-1, 1]
    ])

    class LoraDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, idx: int) -> dict:
            row = rows[idx]
            with Image.open(proc_dir / row["file_name"]) as im:
                pixel_values = tf(im.convert("RGB"))
            ids = tokenizer(
                row["text"], padding="max_length", truncation=True,
                max_length=tokenizer.model_max_length, return_tensors="pt",
            ).input_ids[0]
            return {"pixel_values": pixel_values, "input_ids": ids}

    def collate(batch: list[dict]) -> dict:
        return {
            "pixel_values": torch.stack([b["pixel_values"] for b in batch]).float(),
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
        }

    loader = DataLoader(LoraDataset(), batch_size=batch_size, shuffle=True,
                        collate_fn=collate, num_workers=2, drop_last=True)
    return loader, len(rows)


def snr_weights(scheduler, timesteps, gamma: float):
    """Pondération Min-SNR : stabilise la perte en limitant le poids des pas faciles."""
    import torch

    alphas_cumprod = scheduler.alphas_cumprod.to(timesteps.device)[timesteps]
    snr = alphas_cumprod / (1.0 - alphas_cumprod)
    return (torch.minimum(snr, torch.full_like(snr, gamma)) / snr).detach()


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default=None, help="Nom du run (défaut : dérivé de la config)")
    ap.add_argument("--resume", default=None,
                    help="Dossier d'un adaptateur à reprendre (poids seuls : ni optimiseur ni compteur "
                         "de pas, ajuster train.max_steps au nombre de pas restants)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = int(get_nested(cfg, "project.seed", 1234))
    seed_everything(seed)

    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    from common import pick_device

    device = pick_device()
    mixed = get_nested(cfg, "train.mixed_precision", "fp16")
    weight_dtype = resolve_dtype(mixed, device)
    use_amp = device == "cuda" and weight_dtype in (torch.float16, torch.bfloat16)
    if device != "cuda":
        print(f"Device {device} : entraînement en fp32, nettement plus lent. "
              "Lancer sur Colab/Kaggle avec GPU pour les vraies expériences.")

    base = get_nested(cfg, "model.base")
    resolution = int(get_nested(cfg, "model.resolution", 512))
    rank = int(get_nested(cfg, "train.rank", 8))
    max_steps = int(get_nested(cfg, "train.max_steps", 1000))
    accum = int(get_nested(cfg, "train.gradient_accumulation_steps", 1))
    batch_size = int(get_nested(cfg, "train.batch_size", 1))

    name = args.name or run_name(cfg)
    out_dir = ROOT / get_nested(cfg, "train.output_dir", "runs") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run : {name}\n  base={base} rank={rank} steps={max_steps} "
          f"batch={batch_size}x{accum} device={device} dtype={weight_dtype}")

    print("Chargement des composants…")
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=torch.float32)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.to(device, dtype=weight_dtype).eval()
    text_encoder.to(device, dtype=weight_dtype).eval()
    unet.to(device)

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=int(get_nested(cfg, "train.lora_alpha", rank)),
        lora_dropout=float(get_nested(cfg, "train.lora_dropout", 0.0)),
        init_lora_weights="gaussian",
        target_modules=list(get_nested(cfg, "train.target_modules", ["to_q", "to_k", "to_v", "to_out.0"])),
    )
    unet.add_adapter(lora_cfg)
    if args.resume:
        state = torch.load(Path(args.resume) / "adapter_state.pt", map_location="cpu")
        set_peft_model_state_dict(unet, state)
        print(f"Adaptateur repris depuis {args.resume}")

    if get_nested(cfg, "train.gradient_checkpointing", True):
        unet.enable_gradient_checkpointing()

    params = [p for p in unet.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in unet.parameters())
    print(f"Paramètres entraînables : {n_trainable:,} sur {n_total:,} "
          f"({100 * n_trainable / n_total:.3f} %)")

    optimizer = torch.optim.AdamW(params, lr=float(get_nested(cfg, "train.learning_rate", 1e-4)),
                                  betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    loader, n_images = build_dataloader(cfg, tokenizer, resolution, batch_size)
    lr_sched = get_scheduler(
        get_nested(cfg, "train.lr_scheduler", "constant_with_warmup"),
        optimizer=optimizer,
        num_warmup_steps=int(get_nested(cfg, "train.lr_warmup_steps", 0)),
        num_training_steps=max_steps,
    )
    scale_enabled = use_amp and weight_dtype == torch.float16
    try:                                     # torch >= 2.4
        scaler = torch.amp.GradScaler("cuda", enabled=scale_enabled)
    except (AttributeError, TypeError):      # versions antérieures
        scaler = torch.cuda.amp.GradScaler(enabled=scale_enabled)
    gamma = get_nested(cfg, "train.snr_gamma")
    epochs = math.ceil(max_steps * accum / max(1, len(loader)))
    print(f"{n_images} images, {len(loader)} batches/epoch, ~{epochs} epochs pour {max_steps} pas")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log = {"run": name, "config": cfg, "n_images": n_images,
           "trainable_params": n_trainable, "device": device, "steps": []}
    checkpoint_every = int(get_nested(cfg, "train.checkpoint_every", 0) or 0)
    max_grad_norm = float(get_nested(cfg, "train.max_grad_norm", 1.0))

    def save_adapter(target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        state = get_peft_model_state_dict(unet)
        torch.save(state, target / "adapter_state.pt")
        from diffusers import StableDiffusionPipeline
        StableDiffusionPipeline.save_lora_weights(
            save_directory=str(target),
            unet_lora_layers=convert_state_dict_to_diffusers(state),
            safe_serialization=True,
        )

    step, running, t0 = 0, [], time.time()
    unet.train()
    while step < max_steps:
        for batch in loader:
            with torch.autocast(device_type=device, dtype=weight_dtype, enabled=use_amp):
                pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                latents = latents.to(torch.float32)
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                          (bsz,), device=device).long()
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                enc = text_encoder(batch["input_ids"].to(device))[0].to(torch.float32)
                pred = unet(noisy, timesteps, enc).sample

                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise
                if gamma:
                    per_sample = F.mse_loss(pred.float(), target.float(), reduction="none")
                    per_sample = per_sample.mean(dim=list(range(1, len(per_sample.shape))))
                    loss = (per_sample * snr_weights(noise_scheduler, timesteps, float(gamma))).mean()
                else:
                    loss = F.mse_loss(pred.float(), target.float(), reduction="mean")

            scaler.scale(loss / accum).backward()
            running.append(loss.item())

            if len(running) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                lr_sched.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % 10 == 0 or step == 1:
                    window = sum(running[-accum * 10:]) / len(running[-accum * 10:])
                    elapsed = time.time() - t0
                    mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
                    print(f"  pas {step:5d}/{max_steps}  perte {window:.4f}  "
                          f"lr {lr_sched.get_last_lr()[0]:.2e}  {elapsed / step:.2f} s/pas  "
                          f"pic VRAM {mem:.2f} Go")
                    log["steps"].append({"step": step, "loss": window,
                                         "lr": lr_sched.get_last_lr()[0],
                                         "elapsed_s": round(elapsed, 1),
                                         "peak_vram_gb": round(mem, 3)})
                if checkpoint_every and step % checkpoint_every == 0 and step < max_steps:
                    save_adapter(out_dir / f"checkpoint-{step}")
                    print(f"  checkpoint-{step} enregistré")
                if step >= max_steps:
                    break

    total = time.time() - t0
    save_adapter(out_dir)
    log.update({
        "total_seconds": round(total, 1),
        "seconds_per_step": round(total / max(1, step), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if device == "cuda" else None,
        "final_loss": round(sum(running[-50:]) / max(1, len(running[-50:])), 5),
    })
    write_json(out_dir / "train_log.json", log)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\nTerminé en {total / 60:.1f} min — adaptateur dans {out_dir}")
    print(f"Génération : python src/generate.py --lora {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
