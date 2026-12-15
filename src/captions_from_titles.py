#!/usr/bin/env python3
"""Dérive des légendes variées à partir des titres Wikimedia (data/raw/credits.csv).

Pourquoi : des légendes toutes identiques empêchent le modèle de séparer le style
(ce qu'on veut apprendre, porté par le token) du contenu (ce qui varie : support,
lieu, couleur). Une légende doit décrire ce qui change d'une image à l'autre.

Ce script ne remplace pas la relecture humaine : il produit un premier jet
descriptif et traçable, bien meilleur qu'une légende unique recopiée partout.
Sans GPU ni modèle, contrairement à src/caption.py (BLIP).

Usage
-----
  python src/captions_from_titles.py --dry-run
  python src/captions_from_titles.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, base_argparser, get_nested, load_config, rel  # noqa: E402

# Indices lus dans le titre -> support décrit dans la légende.
# L'ordre compte : la première correspondance gagne.
SUPPORTS: list[tuple[str, str]] = [
    (r"fountain|fontaine|brunnen", "tiled fountain"),
    (r"\bdoor|porte|gate\b", "carved door with tiled frame"),
    (r"ceiling|roof|saghfe|plafond", "tiled ceiling"),
    (r"floor|pavement|sol\b", "tiled floor"),
    (r"minaret|tower", "tiled minaret"),
    (r"column|pillar|colonne", "tiled column"),
    (r"courtyard|patio|sahn", "tiled courtyard wall"),
    (r"mosque|masjed|masjid|mosqu", "tiled wall of a mosque"),
    (r"madrasa|medersa|school", "tiled wall of a madrasa"),
    (r"palace|palais|mechouar|alhambra|kasbah|telouet", "tiled wall of a palace"),
    (r"tomb|mausoleum|aramgah|shrine", "tiled wall of a mausoleum"),
    (r"museum|exposition|pavilion|pabell|epcot", "tiled panel on display"),
    (r"grammar of ornament|plate|illustration|vintage", "flat illustration of a geometric tile pattern"),
    (r"panel|tile|zellij|zellige|azulejo|mosaic|alicatado", "tiled panel"),
]

PLACES = {
    "fez": "Fez", "fes": "Fez", "meknes": "Meknes", "marrakech": "Marrakech",
    "tangier": "Tangier", "rabat": "Rabat", "tlemcen": "Tlemcen", "alger": "Algiers",
    "algiers": "Algiers", "telouet": "Telouet", "volubilis": "Volubilis",
    "sevilla": "Seville", "granada": "Granada", "alhambra": "the Alhambra",
    "bukhara": "Bukhara", "bucharа": "Bukhara", "hafez": "Shiraz",
}


# Teintes nommées, en degrés HSV (0-360). La couleur est une vraie variable de
# l'image : la nommer aide le modèle à ne PAS l'absorber dans le style appris.
HUES = [
    (15, "red"), (45, "ochre"), (70, "yellow"), (160, "green"),
    (200, "turquoise"), (255, "blue"), (290, "purple"), (340, "pink"), (360, "red"),
]


def dominant_colors(path: Path, max_names: int = 2) -> list[str]:
    """Deux teintes dominantes d'une image, en ignorant les pixels désaturés."""
    from PIL import Image

    with Image.open(path) as im:
        small = im.convert("RGB").resize((64, 64), Image.LANCZOS).convert("HSV")
    counts: dict[str, int] = {}
    neutral = 0
    for h, sat, val in small.getdata():
        if sat < 60 or val < 40:            # gris, blanc cassé, ombre
            neutral += 1
            continue
        degrees = h * 360 / 255
        name = next(label for bound, label in HUES if degrees <= bound)
        counts[name] = counts.get(name, 0) + 1
    names = [n for n, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:max_names]]
    if neutral > 64 * 64 * 0.45:            # fond majoritairement clair
        names.append("white")
    return names[:max_names]


def readable(title: str) -> str:
    """Titre Commons -> texte lisible, sans numéro de fichier ni extension."""
    text = re.sub(r"^File:", "", title)
    text = re.sub(r"\.[A-Za-z0-9]+$", "", text)
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\b\d{6,}\b", " ", text)          # identifiants Flickr
    return re.sub(r"\s+", " ", text).strip()


def caption_for(title: str, token: str, colors: list[str] | None = None) -> str:
    low = readable(title).lower()
    support = next((label for pattern, label in SUPPORTS if re.search(pattern, low)), "tiled wall")
    place = next((name for key, name in PLACES.items() if key in low), None)
    caption = f"a photo of a {token} {support}"
    if "illustration" in support:
        caption = f"a {token} {support}"
    if place:
        caption += f", {place}"
    if colors:
        caption += ", " + " and ".join(colors)
    return caption


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--credits", default="data/raw/credits.csv")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-colors", action="store_true",
                    help="N'ajoute pas les teintes dominantes à la légende")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    token = get_nested(cfg, "project.concept_token", "zlg style")
    proc_dir = ROOT / get_nested(cfg, "data.processed_dir")
    img_dir = proc_dir / "images"
    captions_path = proc_dir / "captions.csv"

    if not img_dir.exists():
        print("Lancer d'abord src/prepare_dataset.py.", file=sys.stderr)
        return 1

    credits_path = ROOT / args.credits
    titles: dict[str, str] = {}
    if credits_path.exists():
        with credits_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                titles[Path(row["file"]).stem] = row.get("title", "")
    else:
        print(f"{rel(credits_path)} absent : repli sur les noms de fichiers.")

    rows, counts = [], {}
    for path in sorted(img_dir.glob("*.jpg")):
        source = titles.get(path.stem) or path.stem
        colors = None if args.no_colors else dominant_colors(path)
        caption = caption_for(source, token, colors)
        counts[caption] = counts.get(caption, 0) + 1
        rows.append({"file": path.name, "caption": caption})
        print(f"  {path.name[:42]:44s} {caption}")

    uniques = len(counts)
    print(f"\n{len(rows)} légendes, {uniques} formulations distinctes")
    if uniques < max(3, len(rows) // 5):
        print("Trop peu de variété : enrichir à la main avant d'entraîner.")
    for caption, n in sorted(counts.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  x{n:2d}  {caption}")

    if args.dry_run:
        print("\nMode --dry-run : captions.csv inchangé.")
        return 0

    with captions_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nÉcrit dans {rel(captions_path)} — à relire, puis relancer src/prepare_dataset.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
