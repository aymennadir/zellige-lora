#!/usr/bin/env python3
"""Pilote les entraînements sur Kaggle depuis la ligne de commande.

Contrairement à Colab, Kaggle expose une vraie API : on pousse le code et les
données comme un jeu de données privé, on lance un notebook headless sur leur
GPU, et on récupère les sorties. La session ne dépend plus d'un onglet ouvert.

Identifiants : variables KAGGLE_USERNAME / KAGGLE_KEY, ou ~/.kaggle/kaggle.json.
Rien n'est écrit dans le dépôt.

Étapes
------
  python src/kaggle_run.py init --username <pseudo>   # écrit les métadonnées
  python src/kaggle_run.py push-code                  # code + images -> jeu de données privé
  python src/kaggle_run.py push                       # lance le notebook sur GPU
  python src/kaggle_run.py status                     # état de l'exécution
  python src/kaggle_run.py fetch                      # rapatrie runs/ et results/
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, write_json  # noqa: E402

KAGGLE_DIR = ROOT / "kaggle"
CODE_DIR = KAGGLE_DIR / "code_dataset"
DATASET_SLUG = "lora-zellige-code"
# Kaggle dérive le slug du TITRE : les deux doivent concorder, sinon push et status
# ne désignent pas le même noyau.
KERNEL_TITLE = "lora zellige entrainement"
KERNEL_SLUG = "lora-zellige-entrainement"

# Ce qui part sur Kaggle : le code, les configs, les images brutes et les légendes.
# Pas les poids, pas les résultats, pas d'identifiants.
INCLUDE = ["src", "configs", "demo", "data/download_commons.py", "requirements-colab.txt"]
INCLUDE_DATA = ["data/raw", "data/processed/captions.csv"]


def kaggle_cli() -> str:
    """Chemin du client kaggle : `python -m kaggle` n'est pas exécutable en 1.7.x."""
    found = shutil.which("kaggle")
    if found:
        return found
    import site

    for base in filter(None, [site.getuserbase(), sys.prefix]):
        candidate = Path(base) / "bin" / "kaggle"
        if candidate.exists():
            return str(candidate)
    raise SystemExit("Client kaggle introuvable : pip install --user kaggle")


def kaggle_env() -> dict:
    """Prépare l'authentification sans jamais afficher le jeton.

    Deux formats coexistent chez Kaggle :
      - ancien : kaggle.json ou KAGGLE_USERNAME + KAGGLE_KEY (auth Basic) ;
      - nouveau : jeton « KGAT_… » en Bearer, via KAGGLE_API_TOKEN.
    Le wrapper `authenticate()` exige malgré tout un couple pseudo/clé : on lui
    en fournit un factice, l'autorisation réelle passant par le Bearer.
    """
    env = {**os.environ}
    token_file = Path.home() / ".kaggle" / "access_token"
    if not env.get("KAGGLE_API_TOKEN") and token_file.exists():
        env["KAGGLE_API_TOKEN"] = token_file.read_text().strip()

    if env.get("KAGGLE_API_TOKEN"):
        env.setdefault("KAGGLE_USERNAME", username_from_metadata() or "")
        env.setdefault("KAGGLE_KEY", "unused-bearer-auth")
        if not env["KAGGLE_USERNAME"]:
            raise SystemExit("Pseudo Kaggle inconnu : lancer init --username <pseudo>")
        return env

    if (env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY")) \
            or (Path.home() / ".kaggle" / "kaggle.json").exists():
        return env

    raise SystemExit(
        "Identifiants Kaggle absents. Au choix :\n"
        "  echo '<jeton KGAT_…>' > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token\n"
        "  ou ~/.kaggle/kaggle.json (chmod 600)\n"
        "  ou export KAGGLE_USERNAME=<pseudo> KAGGLE_KEY=<clé>")


def username_from_metadata() -> str | None:
    meta = KAGGLE_DIR / "kernel-metadata.json"
    if meta.exists():
        return json.loads(meta.read_text())["id"].split("/")[0]
    return None


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Appelle le client Kaggle sans jamais afficher le jeton."""
    env = kaggle_env()
    cmd = [kaggle_cli(), *args]
    print("$ kaggle", " ".join(args))
    proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out.strip())
    if check and proc.returncode != 0:
        raise SystemExit(f"Échec de la commande Kaggle (code {proc.returncode})")
    return proc


def username() -> str:
    user = username_from_metadata() or os.environ.get("KAGGLE_USERNAME")
    if user:
        return user
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        return json.loads(cfg.read_text())["username"]
    raise SystemExit("Pseudo Kaggle inconnu : passer --username ou définir KAGGLE_USERNAME.")


def cmd_init(user: str) -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(KAGGLE_DIR / "kernel-metadata.json", {
        "id": f"{user}/{KERNEL_SLUG}",
        "title": KERNEL_TITLE,
        "code_file": "run_kernel.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,          # requis : téléchargement du modèle de base
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(CODE_DIR / "dataset-metadata.json", {
        "title": "LoRA zellige - code et images",
        "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    })
    print(f"Métadonnées écrites pour {user} :")
    print(f"  noyau        {user}/{KERNEL_SLUG}")
    print(f"  jeu de code  {user}/{DATASET_SLUG}")


def cmd_push_code(new_version: bool) -> None:
    if not (CODE_DIR / "dataset-metadata.json").exists():
        raise SystemExit("Lancer d'abord : python src/kaggle_run.py init --username <pseudo>")
    for item in list(CODE_DIR.glob("*")):
        if item.name != "dataset-metadata.json":
            shutil.rmtree(item) if item.is_dir() else item.unlink()

    payload = CODE_DIR / "projet.zip"
    n = 0
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE + INCLUDE_DATA:
            src = ROOT / rel
            if not src.exists():
                print(f"  absent, ignoré : {rel}")
                continue
            if src.is_file():
                zf.write(src, rel); n += 1
            else:
                for f in src.rglob("*"):
                    if f.is_file() and "__pycache__" not in f.parts and f.name != "credits.csv":
                        zf.write(f, str(f.relative_to(ROOT))); n += 1
            # credits.csv contient les attributions : il part aussi
        credits = ROOT / "data/raw/credits.csv"
        if credits.exists():
            zf.write(credits, "data/raw/credits.csv"); n += 1
    print(f"{n} fichiers, {payload.stat().st_size / 2**20:.1f} Mo")

    if new_version:
        kaggle("datasets", "version", "-p", str(CODE_DIR), "-m", "mise à jour du code", "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(CODE_DIR), "-r", "zip")
        print("Si le jeu existe déjà : relancer avec --new-version")


def cmd_push() -> None:
    notebook = KAGGLE_DIR / "run_kernel.ipynb"
    if not notebook.exists():
        raise SystemExit(f"{notebook} manquant.")
    kaggle("kernels", "push", "-p", str(KAGGLE_DIR))
    print(f"\nSuivi : python src/kaggle_run.py status")
    print(f"Page   : https://www.kaggle.com/code/{username()}/{KERNEL_SLUG}")


def cmd_status() -> None:
    kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG}", check=False)


def cmd_fetch(out: str) -> None:
    dest = ROOT / out
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{KERNEL_SLUG}", "-p", str(dest))
    print(f"\nSorties dans {dest}")
    for f in sorted(dest.rglob("*"))[:30]:
        if f.is_file():
            print(f"  {f.relative_to(dest)}  ({f.stat().st_size / 1024:.0f} Ko)")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="écrit kernel-metadata.json et dataset-metadata.json")
    p.add_argument("--username", required=True)
    p = sub.add_parser("push-code", help="envoie code + images comme jeu de données privé")
    p.add_argument("--new-version", action="store_true", help="si le jeu de données existe déjà")
    sub.add_parser("push", help="lance le notebook sur GPU Kaggle")
    sub.add_parser("status", help="état de l'exécution")
    p = sub.add_parser("fetch", help="rapatrie les sorties")
    p.add_argument("--out", default="results/kaggle")
    args = ap.parse_args()

    if args.cmd == "init":
        cmd_init(args.username)
    elif args.cmd == "push-code":
        cmd_push_code(args.new_version)
    elif args.cmd == "push":
        cmd_push()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "fetch":
        cmd_fetch(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
