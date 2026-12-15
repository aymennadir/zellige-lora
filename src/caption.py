#!/usr/bin/env python3
"""Suggestions de légendes par BLIP, à relire à la main.

Les légendes conditionnent entièrement le respect du texte après entraînement :
le modèle n'apprend que ce qui n'est PAS écrit dans la légende. On décrit donc
ce qui varie (couleur, support, cadrage) et on laisse le style au token.

Usage
-----
  python src/caption.py --dry-run     # affiche les suggestions sans toucher au CSV
  python src/caption.py --overwrite   # remplace les légendes existantes
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, base_argparser, get_nested, load_config, pick_device, rel  # noqa: E402

BLIP = "Salesforce/blip-image-captioning-base"


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--model", default=BLIP)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Écrase aussi les légendes déjà renseignées")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    proc_dir = ROOT / get_nested(cfg, "data.processed_dir")
    img_dir = proc_dir / "images"
    captions_path = proc_dir / "captions.csv"
    token = get_nested(cfg, "project.concept_token", "zlg style")
    domain = get_nested(cfg, "project.caption_domain") or get_nested(cfg, "project.domain", "pattern")
    default = f"a photo of a {token} {domain}"

    if not img_dir.exists():
        print("Lancer d'abord src/prepare_dataset.py.", file=sys.stderr)
        return 1

    import torch
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = pick_device()
    processor = BlipProcessor.from_pretrained(args.model)
    model = BlipForConditionalGeneration.from_pretrained(args.model).to(device).eval()

    existing: dict[str, str] = {}
    if captions_path.exists():
        with captions_path.open(encoding="utf-8") as fh:
            existing = {r["file"]: r["caption"] for r in csv.DictReader(fh) if r.get("file")}

    files = sorted(p.name for p in img_dir.glob("*.jpg"))
    rows: list[dict] = []
    for name in files:
        current = existing.get(name, "")
        if current and current != default and not args.overwrite:
            rows.append({"file": name, "caption": current})
            print(f"{name}: conservée ({current})")
            continue
        with Image.open(img_dir / name) as im:
            inputs = processor(im.convert("RGB"), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=30, num_beams=3)
        raw = processor.decode(out[0], skip_special_tokens=True).strip()
        # Le token déclencheur est inséré en tête : c'est lui qui porte le style appris.
        caption = f"{token}, {raw}" if token.lower() not in raw.lower() else raw
        rows.append({"file": name, "caption": caption})
        print(f"{name}: {caption}")

    if args.dry_run:
        print("\nMode --dry-run : captions.csv inchangé.")
        return 0

    with captions_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} légendes écrites dans {rel(captions_path)}")
    print("Relire et corriger à la main, puis relancer src/prepare_dataset.py pour régénérer metadata.jsonl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
