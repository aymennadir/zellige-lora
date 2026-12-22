# Zellige-LoRA

**Adapter un modèle texte-image à l'ornement marocain**  
*Projet 5 — IA génératives visuelle*

Spécialisation de Stable Diffusion 1.5 sur un domaine visuel unique (zellige et portes
traditionnelles marocaines) à partir de 20 à 50 images sous licence libre, sans
réentraîner le modèle. Tient dans 12 Go de VRAM sur Colab ou Kaggle.

> Sujet : *Projets d'IA génératives visuelle*, projet 5. Livrables attendus : ce dépôt,
> un modèle exécutable sur Colab/Kaggle, une évaluation chiffrée, une démo interactive,
> un rapport de 6 à 8 pages et une soutenance de 10 minutes.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

L'entraînement exige un GPU : sur CPU ou Apple Silicon, le code fonctionne mais en fp32,
hors de toute échelle de temps utile.

## Entraîner sur Google Colab

`notebooks/00_colab.ipynb` fait tout le chemin, du dépôt vide au modèle évalué. En résumé :

1. **`Exécution` → `Modifier le type d'exécution` → `GPU`** (T4, 15 Go ; l'entraînement en
   consomme 6 à 8, le sujet en autorise 12).
2. Monter Google Drive et y renvoyer `runs/`, `data/raw/` et `data/processed/` par liens
   symboliques : Colab coupe la session et tout ce qui est hors Drive est perdu.
3. `git clone` du dépôt, puis `pip install -r requirements-colab.txt` — ce fichier **omet
   volontairement `torch`, `torchvision` et `matplotlib`**, déjà présents sur Colab et liés
   à son pilote CUDA. Installer `requirements.txt` sur Colab casse l'environnement.
4. Un essai à 200 pas (`--name essai_rapide --set train.max_steps=200`) avant d'engager
   une heure de GPU sur un run complet.
5. Checkpoints tous les 250 pas : `--resume runs/<nom>/checkpoint-750` reprend les poids
   après une coupure (ni optimiseur ni compteur de pas : donner les pas restants dans
   `--set train.max_steps=...`).
6. `demo/app.py --share` donne un lien public valable 72 h pour la soutenance.

Ordres de grandeur sur T4 : ~30 à 45 min pour 1000 pas, soit 2 à 3 h pour les 4 runs de
`--mode minimal`. Les durées réelles sont mesurées dans `runs/<nom>/train_log.json`.

## Entraîner sur Kaggle (en ligne de commande)

Contrairement à Colab, Kaggle expose une API : le notebook tourne sans onglet ouvert, et
toute la chaîne se pilote depuis le terminal. Utile pour enchaîner la grille rang × étapes.

```bash
# Identifiants : kaggle.com -> Settings -> API -> Create New Token
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

python src/kaggle_run.py init --username <pseudo>   # métadonnées du noyau et du jeu de données
python src/kaggle_run.py push-code                  # code + images -> jeu de données privé
python src/kaggle_run.py push                       # lance le notebook sur GPU
python src/kaggle_run.py status                     # état de l'exécution
python src/kaggle_run.py fetch                      # rapatrie runs/ et results/
```

`kaggle/run_kernel.ipynb` est le notebook exécuté là-bas : il déballe l'archive, installe
`requirements-colab.txt`, prépare les images, entraîne, génère, évalue. Il démarre sur un
essai à 200 pas (`QUICK = True`) ; passer `QUICK = False` et `SWEEP = True` pour la grille.

Aucun identifiant n'est écrit dans le dépôt (`kaggle.json` est dans `.gitignore`).

## Chaîne complète en cinq commandes

```bash
# 1. Collecter des images libres, avec licences tracées dans data/raw/credits.csv
python data/download_commons.py --find-categories zellige      # repérer les bonnes catégories
python data/download_commons.py --category "Zellij" --limit 30 # descend dans les sous-catégories

# 2. Écarter le hors-sujet (déplacement, pas suppression), puis préparer
mv data/raw/<image_hors_sujet>.jpg data/raw_rejected/
python src/prepare_dataset.py

# 2b. Légendes variées : depuis les titres Commons (sans GPU) ou par BLIP
python src/captions_from_titles.py       # puis relire data/processed/captions.csv
python src/prepare_dataset.py            # régénère metadata.jsonl à partir du CSV

# 3. Entraîner la LoRA
python src/train_lora.py --set train.rank=8 train.max_steps=1000

# 4. Générer avec et sans LoRA, à graines fixées
python src/generate.py --lora runs/lora-zellige_r8_s1000_lr0.0001 --baseline --scales 0.0 0.5 0.8 1.1

# 5. Mesurer respect du texte, coût, surapprentissage
python src/evaluate.py --results results/lora-zellige_r8_s1000_lr0.0001
```

Grille d'expériences rang × étapes, enchaînant entraînement, génération et évaluation :

```bash
python src/sweep.py --mode minimal --dry-run   # affiche les commandes
python src/sweep.py --mode minimal             # 4 runs
python src/sweep.py --mode grid                # 12 runs (rang 4/8/16/32 x 500/1000/2000 pas)
```

Démo — l'adaptateur retenu est versionné, aucun entraînement n'est nécessaire :

```bash
python demo/app.py --lora models/zellige-lora-r8-s1000 --share
```

Ou en un clic depuis `notebooks/05_demo.ipynb`, qui clone le dépôt, installe les
dépendances et lance l'interface avec un lien public. Une session **interactive** est
requise (Colab ou Kaggle en mode interactif) : un noyau en traitement par lots s'arrête
à la fin du script et le lien Gradio meurt avec lui.

## Organisation

| Dossier | Contenu |
|---|---|
| `notebooks/` | `01_donnees`, `02_baseline`, `03_entrainement_lora`, `04_evaluation`, `05_demo` |
| `src/` | `prepare_dataset.py`, `captions_from_titles.py`, `caption.py`, `train_lora.py`, `generate.py`, `evaluate.py`, `sweep.py`, `kaggle_run.py`, `common.py` |
| `configs/` | `base.yaml` (référence), `sweep_rank_steps.yaml` (grille), `prompts_eval.txt` |
| `data/` | `download_commons.py`, `DATA_CARD.md` — aucune image versionnée |
| `results/` | grilles d'images, `metrics.json`, `comparison.md`, `comparison.png` |
| `demo/` | `app.py` (Gradio) et la vidéo de démonstration |
| `models/` | l'adaptateur retenu, rang 8 / 1000 pas, 6 Mo — le livrable |
| `kaggle/` | `run_kernel.ipynb` et métadonnées du noyau, pour l'exécution headless |
| `report/` | `PLAN.md` puis le rapport final |
| `docs/` | `MODEL_CARD.md`, `ETHIQUE.md`, `LICENSE_NOTES.md` |

Toute la configuration passe par `configs/base.yaml`. Chaque script accepte des
surcharges en ligne de commande : `--set train.rank=16 train.max_steps=1500`.

## Ce que l'évaluation mesure

| Mesure | Question |
|---|---|
| `clip_score` | l'image respecte-t-elle le prompt ? |
| `style_similarity` | le style du jeu d'entraînement est-il attrapé ? |
| `nn_train_sim` | l'image est-elle une quasi-copie d'une image d'entraînement (≥ 0,95) ? |
| `nn_holdout_sim` | l'écart avec la mesure précédente trahit-il de la mémorisation ? |
| `diversity` | les quatre graines donnent-elles encore des images différentes ? |
| coût | minutes GPU, s/pas, pic de VRAM, paramètres entraînables |

Les prompts d'évaluation (`configs/prompts_eval.txt`) sont répartis en trois groupes :
fidélité au style, généralisation à des contextes jamais vus, et **contrôle sans le
token déclencheur** — ce dernier vérifie que la LoRA ne contamine pas les prompts
génériques.

## Résultats principaux

Grille mesurée sur Tesla T4 (Kaggle), 39 images, légendes relues à la main.
Tableau complet : [`results/grille/comparison.md`](results/grille/comparison.md),
figure : [`results/grille/comparison.png`](results/grille/comparison.png).

### Configuration retenue : **rang 8, 1000 pas, intensité 0,8**

| | rang 4 | **rang 8** | rang 16 | rang 8 / 2000 pas |
|---|---|---|---|---|
| Paramètres entraînés | 797 184 | **1 594 368** | 3 188 736 | 1 594 368 |
| Capture du style @0,8 | 0,558 | **0,589** | 0,589 | 0,599 |
| Respect du prompt @0,8 | 0,323 | **0,328** | 0,336 | 0,327 |
| Plus proche voisin (max) @0,8 | 0,846 | **0,859** | 0,881 | 0,898 |
| Durée | 38,1 min | **38,1 min** | 38,2 min | 75,6 min |
| Pic de VRAM | 4,15 Go | **4,16 Go** | 4,19 Go | 4,16 Go |

Modèle de base (intensité 0) : style 0,517 — respect du prompt 0,330.

### Ce que la grille montre

**Le rang ne coûte presque rien.** 38,1 min et ~4,16 Go pour le rang 4 comme pour le
rang 16 : le coût est porté par le **nombre de pas**, pas par la taille de l'adaptateur.
Choisir un petit rang pour économiser du GPU n'a donc aucun sens ici.

**Le rang 8 est le point d'équilibre.** Passer de 4 à 8 fait gagner 0,031 de capture du
style ; passer de 8 à 16 n'apporte plus rien (0,589 dans les deux cas) mais fait monter
la similarité au plus proche voisin de 0,859 à 0,881 — plus de mémorisation pour aucun
gain de style.

**Doubler les pas ne paie pas.** 2000 pas coûtent deux fois plus (75,6 min) pour
+0,010 de style à 0,8. Et à intensité 1,1 le run 2000 pas **se dégrade** : respect du
prompt à 0,306, le plus mauvais de la grille, et capture du style qui redescend de
0,599 à 0,591. C'est le signe du surapprentissage.

**Aucune quasi-copie** dans les 512 images générées : la similarité au plus proche
voisin plafonne à 0,900, sous le seuil de 0,95. La tendance reste visible — elle monte
avec le rang et les pas — mais le modèle apprend un style, pas des images.

**Le style se paie en diversité.** Elle passe de 0,266 (modèle de base) à ~0,22 dès que
la LoRA s'applique, dans toutes les configurations.

### Effet de la qualité des données

À rang et pas identiques (8 / 1000), le tri des images et la relecture des légendes
renversent le résultat :

| | Capture du style selon l'intensité |
|---|---|
| 19 images non triées, légendes identiques (200 pas) | 0,533 → 0,505 — **décroissante** |
| 39 images triées, 39 légendes distinctes (1000 pas) | 0,517 → 0,616 — **croissante** |

C'est le résultat le plus net du projet : le travail sur les données pèse plus que le
choix des hyperparamètres.

## Équipe

Projet de groupe (EMSI, 5IASD) : [Mohamed Lemine Ould Cheikh El Moustaphe](https://github.com/MohamedLemine1x), [Aymen Nadir](https://github.com/aymennadir) et [Sami Zriba](https://github.com/samizriba).
Dépôt d'origine : [MohamedLemine1x/lora-zellige-textuel](https://github.com/MohamedLemine1x/lora-zellige-textuel).

## Règles de travail

- Pas de données ni de poids dans Git (`.gitignore` est prévu pour).
- Commits réguliers et explicites ; répartition des tâches par issues.
- Un seul concept dans le jeu d'images, aucun nom d'artiste vivant, licence vérifiée
  pour chaque image (`docs/ETHIQUE.md`).
