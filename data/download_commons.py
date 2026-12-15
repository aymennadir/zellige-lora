#!/usr/bin/env python3
"""Collecte d'images libres depuis Wikimedia Commons, avec traçabilité des licences.

Le cahier des charges impose : 20 à 50 images autorisées, licence vérifiée,
auteur + URL + licence conservés dans un CSV. Ce script produit exactement cela.

Exemples
--------
  python data/download_commons.py --find-categories zellige
  python data/download_commons.py --category "Zellij" --limit 40
  python data/download_commons.py --search "moroccan carved wooden door" --limit 25
  python data/download_commons.py --category "Zellij" --limit 40 --dry-run

Les données téléchargées restent dans data/raw/ (ignoré par Git).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import requests

API = "https://commons.wikimedia.org/w/api.php"
# User-Agent générique : aucune donnée personnelle n'est envoyée au service.
HEADERS = {"User-Agent": "lora-dataset-collector/1.0 (educational project; requests)"}

# Licences acceptées pour un usage pédagogique avec attribution.
# « no restrictions » est le marqueur Flickr Commons des œuvres sans restriction de droits.
ALLOWED = re.compile(r"^(cc0|cc-by(-sa)?-[0-9.]+|public domain|pd-.*|no restrictions)$", re.IGNORECASE)
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def api_get(params: dict, session: requests.Session, attempts: int = 5) -> dict:
    """Appel API avec respect du Retry-After : Commons limite agressivement le débit."""
    params = {**params, "format": "json", "formatversion": "2"}
    resp = None
    for attempt in range(attempts):
        resp = session.get(API, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        wait = float(resp.headers.get("Retry-After", 0)) or 2.0 * (2 ** attempt)
        if attempt < attempts - 1:
            print(f"  HTTP {resp.status_code}, nouvelle tentative dans {wait:.0f} s…")
            time.sleep(wait)
    if resp is not None:
        resp.raise_for_status()
    return {}


def search_categories(session: requests.Session, term: str, limit: int = 15) -> list[str]:
    """Catégories Commons candidates pour un terme — beaucoup de catégories
    « évidentes » sont vides et ne contiennent que des sous-catégories."""
    data = api_get({"action": "query", "list": "search", "srsearch": term,
                    "srnamespace": "14", "srlimit": limit}, session)
    return [m["title"] for m in data.get("query", {}).get("search", [])]


def category_files(session: requests.Session, category: str, limit: int, depth: int) -> list[str]:
    """Fichiers d'une catégorie, en descendant dans ses sous-catégories si besoin."""
    if not category.startswith("Category:"):
        category = f"Category:{category}"
    titles: list[str] = []
    queue: list[tuple[str, int]] = [(category, 0)]
    seen: set[str] = set()
    while queue and len(titles) < limit * 4:
        current, level = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        try:
            data = api_get({"action": "query", "list": "categorymembers", "cmtitle": current,
                            "cmtype": "file|subcat", "cmlimit": "500"}, session)
        except requests.HTTPError as exc:
            # Une sous-catégorie inaccessible ne doit pas perdre ce qui est déjà collecté.
            print(f"  {current} ignorée ({exc.response.status_code})")
            continue
        members = data.get("query", {}).get("categorymembers", [])
        for m in members:
            title = m["title"]
            if title.startswith("Category:"):
                if level < depth:
                    queue.append((title, level + 1))
            elif Path(title).suffix.lower() in EXTS:
                titles.append(title)
        if members:
            print(f"  {current} : {sum(1 for m in members if not m['title'].startswith('Category:'))} fichiers, "
                  f"{sum(1 for m in members if m['title'].startswith('Category:'))} sous-catégories")
        time.sleep(0.6)
    return titles


def search_files(session: requests.Session, term: str, limit: int) -> list[str]:
    data = api_get({"action": "query", "list": "search", "srsearch": f"{term} filetype:bitmap",
                    "srnamespace": "6", "srlimit": min(limit * 3, 500)}, session)
    titles = [m["title"] for m in data.get("query", {}).get("search", [])]
    return [t for t in titles if Path(t).suffix.lower() in EXTS]


def list_titles(session: requests.Session, category: str | None, search: str | None,
                limit: int, depth: int) -> list[str]:
    """Titres de fichiers, par catégorie (avec sous-catégories) ou par recherche."""
    if search:
        return search_files(session, search, limit)
    titles = category_files(session, category, limit, depth)
    if not titles:
        print(f"Catégorie « {category} » sans fichier jusqu'à la profondeur {depth}.")
        cands = search_categories(session, category)
        if cands:
            print("Catégories proches à essayer :")
            for c in cands[:8]:
                print(f"  --category \"{c.replace('Category:', '')}\"")
        print("Repli sur une recherche plein texte.")
        titles = search_files(session, category, limit)
    return titles


def fetch_metadata(session: requests.Session, titles: list[str]) -> list[dict]:
    """Récupère URL, auteur, licence et dimensions par lots de 50 titres."""
    out: list[dict] = []
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        try:
            data = api_get({
                "action": "query", "prop": "imageinfo", "titles": "|".join(chunk),
                "iiprop": "url|extmetadata|size", "iiurlwidth": "1024",
            }, session)
        except requests.HTTPError as exc:
            # Un lot refusé ne doit pas annuler les métadonnées déjà obtenues :
            # on s'arrête proprement avec ce qu'on a.
            print(f"  lot {i // 50 + 1} refusé ({exc.response.status_code}), "
                  f"arrêt avec {len(out)} fiches")
            break
        for page in data.get("query", {}).get("pages", []):
            info = (page.get("imageinfo") or [{}])[0]
            if not info:
                continue
            meta = info.get("extmetadata", {})
            out.append({
                "title": page.get("title", ""),
                "url": info.get("thumburl") or info.get("url", ""),
                "descriptionurl": info.get("descriptionurl", ""),
                "width": info.get("width", 0),
                "height": info.get("height", 0),
                "license": strip_html(meta.get("LicenseShortName", {}).get("value", "")),
                "license_code": meta.get("License", {}).get("value", ""),
                "author": strip_html(meta.get("Artist", {}).get("value", "")),
                "credit": strip_html(meta.get("Credit", {}).get("value", "")),
            })
        time.sleep(0.6)
    return out


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip()


def is_allowed(row: dict) -> bool:
    code = (row.get("license_code") or "").strip().lower()
    short = (row.get("license") or "").strip().lower()
    return bool(ALLOWED.match(code) or ALLOWED.match(short))


def download(url: str, dest: Path, session: requests.Session, attempts: int = 4) -> bool:
    """Télécharge un fichier ; renvoie False plutôt que d'interrompre la collecte."""
    for attempt in range(attempts):
        resp = session.get(url, headers=HEADERS, timeout=60)
        if resp.status_code == 200:
            dest.write_bytes(resp.content)
            return True
        wait = float(resp.headers.get("Retry-After", 0)) or 3.0 * (2 ** attempt)
        if attempt < attempts - 1:
            print(f"  HTTP {resp.status_code} sur {dest.name}, pause {wait:.0f} s…")
            time.sleep(wait)
    print(f"  échec : {dest.name} ignoré")
    return False


def safe_name(title: str, idx: int) -> str:
    """Nom de fichier court et sûr, en préservant l'extension : une troncature
    naïve la supprimait, et l'image devenait invisible pour la préparation."""
    name = Path(title.replace("File:", ""))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name.stem)[:70]
    return f"{idx:03d}_{stem}{name.suffix.lower()}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--category", help="Catégorie Commons, ex. \"Zellij\"")
    src.add_argument("--find-categories", help="Liste les catégories candidates pour un terme, puis s'arrête")
    src.add_argument("--search", help="Recherche plein texte")
    ap.add_argument("--limit", type=int, default=40, help="Nombre d'images à conserver (20 à 50 conseillé)")
    ap.add_argument("--out", default="data/raw", help="Dossier de sortie")
    ap.add_argument("--min-side", type=int, default=512, help="Côté minimal de l'original")
    ap.add_argument("--depth", type=int, default=2,
                    help="Profondeur de descente dans les sous-catégories (0 = catégorie seule)")
    ap.add_argument("--dry-run", action="store_true", help="Inventaire et licences, sans téléchargement")
    args = ap.parse_args()

    session = requests.Session()
    if args.find_categories:
        for title in search_categories(session, args.find_categories):
            print(f'  --category "{title.replace("Category:", "")}"')
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = list_titles(session, args.category, args.search, args.limit, args.depth)
    if not titles:
        print("Aucun fichier trouvé pour cette requête.", file=sys.stderr)
        return 1
    print(f"{len(titles)} fichiers candidats, récupération des métadonnées…")

    # On n'interroge que les premiers candidats : chaque lot de 50 coûte un appel,
    # et Commons limite le débit agressivement.
    rows = fetch_metadata(session, titles[:max(args.limit * 3, 60)])
    kept, rejected = [], []
    for row in rows:
        if not is_allowed(row):
            rejected.append((row["title"], row["license"] or row["license_code"] or "licence inconnue"))
            continue
        if min(row["width"] or 0, row["height"] or 0) < args.min_side:
            rejected.append((row["title"], f"trop petite ({row['width']}x{row['height']})"))
            continue
        kept.append(row)
        if len(kept) >= args.limit:
            break

    print(f"{len(kept)} images retenues, {len(rejected)} écartées.")
    for title, why in rejected[:10]:
        print(f"  écartée : {title} — {why}")

    csv_path = out_dir / "credits.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "file", "title", "author", "license", "license_code", "source_url", "query",
        ])
        if new_file:
            writer.writeheader()
        downloaded = 0
        for idx, row in enumerate(kept, start=1):
            fname = safe_name(row["title"], idx)
            if not args.dry_run:
                dest = out_dir / fname
                if not dest.exists():
                    if not download(row["url"], dest, session):
                        continue
                    time.sleep(0.5)
                downloaded += 1
            writer.writerow({
                "file": fname,
                "title": row["title"],
                "author": row["author"],
                "license": row["license"],
                "license_code": row["license_code"],
                "source_url": row["descriptionurl"],
                "query": args.category or args.search,
            })

    if not args.dry_run:
        print(f"{downloaded}/{len(kept)} images téléchargées")
    print(f"Crédits écrits dans {csv_path}")
    if args.dry_run:
        print("Mode --dry-run : aucune image téléchargée.")
    else:
        print(f"Images dans {out_dir}/ — relire credits.csv et supprimer à la main ce qui ne convient pas :")
        print("  hors sujet, flou, filigrane, et surtout toute image montrant des personnes identifiables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
