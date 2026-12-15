#!/usr/bin/env python3
"""Préparation du mini-jeu LoRA : dédoublonnage, recadrage 512x512, légendes, découpage.

Étapes
------
1. lecture de data/raw/, rejet des images trop petites ;
2. suppression des quasi-doublons par hash perceptuel (dHash) ;
3. recadrage centré + redimensionnement à la résolution du modèle ;
4. création/relecture de data/processed/captions.csv — éditable à la main ;
5. écriture de metadata.jsonl (entraînement) et holdout.jsonl (généralisation).

Usage
-----
  python src/prepare_dataset.py
  python src/prepare_dataset.py --set data.n_holdout=10 model.resolution=512
  python src/prepare_dataset.py --report          # n'écrit rien, affiche le diagnostic
"""
from __future__ import annotations

import csv
import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, base_argparser, get_nested, load_config, rel, seed_everything, write_jsonl,
)

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(image: Image.Image, size: int = 8) -> int:
    """Hash perceptuel par différence de gradients horizontaux."""
    small = image.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(small.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | int(left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def square_resize(image: Image.Image, size: int, center_crop: bool) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    if center_crop:
        side = min(image.size)
        left = (image.width - side) // 2
        top = (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
    return image.resize((size, size), Image.LANCZOS)


def default_caption(token: str, domain: str) -> str:
    return f"a photo of a {token} {domain}"


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--report", action="store_true", help="Diagnostic seul, sans écriture")
    ap.add_argument("--force", action="store_true", help="Vide data/processed/images avant régénération")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(int(get_nested(cfg, "project.seed", 1234)))

    raw_dir = ROOT / get_nested(cfg, "data.raw_dir")
    proc_dir = ROOT / get_nested(cfg, "data.processed_dir")
    img_dir = proc_dir / "images"
    resolution = int(get_nested(cfg, "model.resolution", 512))
    center_crop = bool(get_nested(cfg, "data.center_crop", True))
    threshold = int(get_nested(cfg, "data.dedup_hamming_threshold", 6))
    token = get_nested(cfg, "project.concept_token", "zlg style")
    domain = get_nested(cfg, "project.caption_domain") or get_nested(cfg, "project.domain", "pattern")

    files = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if not files:
        print(f"Aucune image dans {raw_dir}. Lancer d'abord data/download_commons.py.", file=sys.stderr)
        return 1
    print(f"{len(files)} fichiers bruts dans {raw_dir}")

    kept: list[tuple[Path, int]] = []
    skipped_small, skipped_dup, unreadable = [], [], []
    for path in files:
        try:
            with Image.open(path) as im:
                im.load()
                if min(im.size) < resolution:
                    skipped_small.append((path.name, f"{im.width}x{im.height}"))
                    continue
                h = dhash(im)
        except Exception as exc:  # fichier corrompu ou format non géré
            unreadable.append((path.name, type(exc).__name__))
            continue
        twin = next((other.name for other, oh in kept if hamming(h, oh) <= threshold), None)
        if twin:
            skipped_dup.append((path.name, twin))
            continue
        kept.append((path, h))

    print(f"  retenues           : {len(kept)}")
    print(f"  trop petites       : {len(skipped_small)} (< {resolution} px de côté)")
    print(f"  quasi-doublons     : {len(skipped_dup)} (dHash <= {threshold})")
    print(f"  illisibles         : {len(unreadable)}")
    for name, twin in skipped_dup[:8]:
        print(f"    doublon : {name} ~ {twin}")

    if len(kept) < 20:
        print(f"\nAttention : {len(kept)} images seulement. Le cahier des charges demande 20 à 50.")
    elif len(kept) > 50:
        print(f"\nAttention : {len(kept)} images. Au-delà de 50, la LoRA quitte le cadre demandé.")

    if args.report:
        print("\nMode --report : rien n'a été écrit.")
        return 0

    if args.force and img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    for path, _ in kept:
        dest = img_dir / f"{path.stem}.jpg"
        with Image.open(path) as im:
            square_resize(im, resolution, center_crop).save(dest, "JPEG", quality=95)
        names.append(dest.name)

    # Légendes : le CSV existant est la source de vérité, pour ne jamais écraser une relecture humaine.
    captions_path = proc_dir / "captions.csv"
    captions: dict[str, str] = {}
    if captions_path.exists():
        with captions_path.open(encoding="utf-8") as fh:
            captions = {r["file"]: r["caption"] for r in csv.DictReader(fh) if r.get("file")}
        print(f"\n{len(captions)} légendes relues depuis {rel(captions_path)}")
    added = 0
    for name in names:
        if not captions.get(name):
            captions[name] = default_caption(token, domain)
            added += 1
    with captions_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "caption"])
        writer.writeheader()
        for name in names:
            writer.writerow({"file": name, "caption": captions[name]})
    if added:
        print(f"{added} légendes par défaut ajoutées — À RELIRE : {rel(captions_path)}")
        print("  Chaque légende doit être courte, descriptive et contenir le token "
              f"« {token} ». Voir aussi src/caption.py pour des suggestions automatiques.")

    rows = [{"file_name": f"images/{n}", "text": captions[n]} for n in names]
    random.shuffle(rows)
    n_holdout = min(int(get_nested(cfg, "data.n_holdout", 8)), max(0, len(rows) - 15))
    holdout, train_rows = rows[:n_holdout], rows[n_holdout:]

    write_jsonl(ROOT / get_nested(cfg, "data.metadata"), train_rows)
    write_jsonl(ROOT / get_nested(cfg, "data.holdout_metadata"), holdout)
    print(f"\nEntraînement : {len(train_rows)} images -> {get_nested(cfg, 'data.metadata')}")
    print(f"Généralisation : {len(holdout)} images -> {get_nested(cfg, 'data.holdout_metadata')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
