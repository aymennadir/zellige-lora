#!/usr/bin/env python3
"""Lance la grille d'expériences rang x étapes, puis génère et évalue chaque run.

Usage
-----
  python src/sweep.py --mode minimal          # 4 runs conseillés si le GPU est compté
  python src/sweep.py --mode grid             # grille complète (12 runs)
  python src/sweep.py --mode minimal --dry-run
"""
from __future__ import annotations

import itertools
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, base_argparser, get_nested, load_config, run_name, set_nested  # noqa: E402


def build_combos(sweep: dict, mode: str) -> list[dict]:
    if mode == "minimal":
        return [dict(c) for c in sweep.get("minimal", [])]
    grid = sweep.get("grid", {})
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def main() -> int:
    ap = base_argparser(__doc__)
    ap.add_argument("--sweep", default=str(ROOT / "configs" / "sweep_rank_steps.yaml"))
    ap.add_argument("--mode", choices=["minimal", "grid"], default="minimal")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="Ignore les runs déjà entraînés")
    ap.add_argument("--scales", nargs="*", default=["0.0", "0.5", "0.8", "1.1"])
    args = ap.parse_args()

    base_cfg = load_config(args.config, args.overrides)
    sweep = yaml.safe_load(Path(args.sweep).read_text(encoding="utf-8"))
    combos = build_combos(sweep, args.mode)
    tied = sweep.get("tied", {})
    python = sys.executable

    print(f"{len(combos)} runs prévus ({args.mode})")
    done: list[str] = []
    for i, combo in enumerate(combos, start=1):
        cfg = {**base_cfg}
        overrides = []
        for key, value in combo.items():
            set_nested(cfg, key, value)
            overrides.append(f"{key}={value}")
        for key, source in tied.items():            # ex. lora_alpha = rank
            value = get_nested(cfg, source)
            set_nested(cfg, key, value)
            overrides.append(f"{key}={value}")

        name = run_name(cfg)
        run_dir = ROOT / get_nested(cfg, "train.output_dir", "runs") / name
        res_dir = ROOT / get_nested(cfg, "eval.results_dir", "results") / name
        print(f"\n[{i}/{len(combos)}] {name}\n  surcharges : {' '.join(overrides)}")

        cmds = []
        if args.skip_existing and (run_dir / "train_log.json").exists():
            print("  entraînement déjà présent, ignoré")
        else:
            cmds.append([python, str(ROOT / "src" / "train_lora.py"),
                         "--config", args.config, "--set", *overrides])
        cmds.append([python, str(ROOT / "src" / "generate.py"), "--config", args.config,
                     "--lora", str(run_dir), "--baseline", "--scales", *args.scales,
                     "--set", *overrides])

        if args.dry_run:
            for cmd in cmds:
                print("  $", " ".join(cmd))
            done.append(str(res_dir))
            continue

        t0 = time.time()
        for cmd in cmds:
            proc = subprocess.run(cmd, cwd=ROOT)
            if proc.returncode != 0:
                print(f"  ÉCHEC ({proc.returncode}) sur : {' '.join(cmd)}", file=sys.stderr)
                break
        else:
            done.append(str(res_dir))
            print(f"  terminé en {(time.time() - t0) / 60:.1f} min")

    if done and not args.dry_run:
        print("\nÉvaluation comparative…")
        subprocess.run([python, str(ROOT / "src" / "evaluate.py"), "--config", args.config,
                        "--results", *done, "--compare"], cwd=ROOT)
    elif args.dry_run:
        print("\n$ " + " ".join([python, "src/evaluate.py", "--results", *done, "--compare"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
