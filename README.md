# Zellige-LoRA

**Adapting a text-to-image model to Moroccan ornament**  
*Project 5 — Visual generative AI*

Specializing Stable Diffusion 1.5 on a single visual domain (zellige and traditional
Moroccan doors) from 20 to 50 freely licensed images, without retraining the model.
Fits in 12 GB of VRAM on Colab or Kaggle.

> Assignment: *Visual generative AI projects*, project 5. Expected deliverables: this
> repository, a model that runs on Colab/Kaggle, a quantitative evaluation, an interactive
> demo, a 6 to 8 page report and a 10-minute oral defense.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training requires a GPU: on CPU or Apple Silicon, the code runs but in fp32, far too
slowly to be practical.

## Training on Google Colab

`notebooks/00_colab.ipynb` covers the whole path, from an empty repository to an evaluated
model. In short:

1. **`Runtime` → `Change runtime type` → `GPU`** (T4, 15 GB; training uses 6 to 8 GB of it,
   and the assignment allows 12).
2. Mount Google Drive and redirect `runs/`, `data/raw/` and `data/processed/` to it with
   symbolic links: Colab ends sessions, and everything outside Drive is lost.
3. `git clone` the repository, then `pip install -r requirements-colab.txt` — this file
   **deliberately omits `torch`, `torchvision` and `matplotlib`**, which are already
   installed on Colab and tied to its CUDA driver. Installing `requirements.txt` on Colab
   breaks the environment.
4. A 200-step trial (`--name essai_rapide --set train.max_steps=200`) before committing an
   hour of GPU time to a full run.
5. Checkpoints every 250 steps: `--resume runs/<name>/checkpoint-750` reloads the weights
   after an interruption (neither the optimizer nor the step counter: give the remaining
   steps in `--set train.max_steps=...`).
6. `demo/app.py --share` provides a public link valid for 72 hours for the defense.

Orders of magnitude on a T4: ~30 to 45 min for 1000 steps, so 2 to 3 hours for the 4 runs of
`--mode minimal`. Actual durations are recorded in `runs/<name>/train_log.json`.

## Training on Kaggle (from the command line)

Unlike Colab, Kaggle exposes an API: the notebook runs without an open tab, and the whole
workflow is controlled from the terminal. Useful for running the rank × steps grid.

```bash
# Credentials: kaggle.com -> Settings -> API -> Create New Token
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

python src/kaggle_run.py init --username <username>  # kernel and dataset metadata
python src/kaggle_run.py push-code                  # code + images -> private dataset
python src/kaggle_run.py push                       # starts the notebook on a GPU
python src/kaggle_run.py status                     # run status
python src/kaggle_run.py fetch                      # brings back runs/ and results/
```

`kaggle/run_kernel.ipynb` is the notebook that runs there: it unpacks the archive, installs
`requirements-colab.txt`, prepares the images, trains, generates and evaluates. It starts
with a 200-step trial (`QUICK = True`); set `QUICK = False` and `SWEEP = True` for the grid.

No credentials are written to the repository (`kaggle.json` is in `.gitignore`).

## Full workflow in five commands

```bash
# 1. Collect freely licensed images, with licenses tracked in data/raw/credits.csv
python data/download_commons.py --find-categories zellige      # find the right categories
python data/download_commons.py --category "Zellij" --limit 30 # goes down into subcategories

# 2. Set aside off-topic images (moved, not deleted), then prepare
mv data/raw/<off_topic_image>.jpg data/raw_rejected/
python src/prepare_dataset.py

# 2b. Varied captions: from Commons titles (no GPU) or with BLIP
python src/captions_from_titles.py       # then review data/processed/captions.csv
python src/prepare_dataset.py            # regenerates metadata.jsonl from the CSV

# 3. Train the LoRA
python src/train_lora.py --set train.rank=8 train.max_steps=1000

# 4. Generate with and without LoRA, with fixed seeds
python src/generate.py --lora runs/lora-zellige_r8_s1000_lr0.0001 --baseline --scales 0.0 0.5 0.8 1.1

# 5. Measure prompt adherence, cost and overfitting
python src/evaluate.py --results results/lora-zellige_r8_s1000_lr0.0001
```

Rank × steps experiment grid, chaining training, generation and evaluation:

```bash
python src/sweep.py --mode minimal --dry-run   # prints the commands
python src/sweep.py --mode minimal             # 4 runs
python src/sweep.py --mode grid                # 12 runs (rank 4/8/16/32 x 500/1000/2000 steps)
```

Demo — the selected adapter is versioned, so no training is needed:

```bash
python demo/app.py --lora models/zellige-lora-r8-s1000 --share
```

Or in one click from `notebooks/05_demo.ipynb`, which clones the repository, installs the
dependencies and starts the interface with a public link. An **interactive** session is
required (Colab, or Kaggle in interactive mode): a batch kernel stops at the end of the
script, and the Gradio link dies with it.

## Organization

| Folder | Contents |
|---|---|
| `notebooks/` | `01_donnees`, `02_baseline`, `03_entrainement_lora`, `04_evaluation`, `05_demo` |
| `src/` | `prepare_dataset.py`, `captions_from_titles.py`, `caption.py`, `train_lora.py`, `generate.py`, `evaluate.py`, `sweep.py`, `kaggle_run.py`, `common.py` |
| `configs/` | `base.yaml` (reference), `sweep_rank_steps.yaml` (grid), `prompts_eval.txt` |
| `data/` | `download_commons.py`, `DATA_CARD.md` — no images are versioned |
| `results/` | image grids, `metrics.json`, `comparison.md`, `comparison.png` |
| `demo/` | `app.py` (Gradio) and the demo video |
| `models/` | the selected adapter, rank 8 / 1000 steps, 6 MB — the deliverable |
| `kaggle/` | `run_kernel.ipynb` and kernel metadata, for headless execution |
| `docs/` | `MODEL_CARD.md`, `ETHIQUE.md` (ethics), `LICENSE_NOTES.md` |

All configuration goes through `configs/base.yaml`. Every script accepts command-line
overrides: `--set train.rank=16 train.max_steps=1500`.

## What the evaluation measures

| Metric | Question |
|---|---|
| `clip_score` | does the image follow the prompt? |
| `style_similarity` | has the style of the training set been captured? |
| `nn_train_sim` | is the image a near-copy of a training image (≥ 0.95)? |
| `nn_holdout_sim` | does the gap with the previous metric reveal memorization? |
| `diversity` | do the four seeds still produce different images? |
| cost | GPU minutes, s/step, peak VRAM, trainable parameters |

The evaluation prompts (`configs/prompts_eval.txt`) are divided into three groups: style
fidelity, generalization to contexts never seen before, and **control without the trigger
token** — the last group checks that the LoRA does not contaminate generic prompts.

## Main results

Grid measured on a Tesla T4 (Kaggle), 39 images, captions reviewed by hand.
Full table: [`results/grille/comparison.md`](results/grille/comparison.md),
figure: [`results/grille/comparison.png`](results/grille/comparison.png).

### Selected configuration: **rank 8, 1000 steps, scale 0.8**

| | rank 4 | **rank 8** | rank 16 | rank 8 / 2000 steps |
|---|---|---|---|---|
| Trained parameters | 797,184 | **1,594,368** | 3,188,736 | 1,594,368 |
| Style capture @0.8 | 0.558 | **0.589** | 0.589 | 0.599 |
| Prompt adherence @0.8 | 0.323 | **0.328** | 0.336 | 0.327 |
| Nearest neighbor (max) @0.8 | 0.846 | **0.859** | 0.881 | 0.898 |
| Duration | 38.1 min | **38.1 min** | 38.2 min | 75.6 min |
| Peak VRAM | 4.15 GB | **4.16 GB** | 4.19 GB | 4.16 GB |

Base model (scale 0): style 0.517 — prompt adherence 0.330.

### What the grid shows

**Rank costs almost nothing.** 38.1 min and ~4.16 GB for rank 4 as well as rank 16: the
cost comes from the **number of steps**, not from the size of the adapter. Choosing a small
rank to save GPU time therefore makes no sense here.

**Rank 8 is the balance point.** Going from 4 to 8 gains 0.031 in style capture; going from
8 to 16 adds nothing (0.589 in both cases) but raises the nearest-neighbor similarity from
0.859 to 0.881 — more memorization for no style gain.

**Doubling the steps does not pay off.** 2000 steps cost twice as much (75.6 min) for
+0.010 in style at 0.8. And at scale 1.1, the 2000-step run **degrades**: prompt adherence
at 0.306, the worst in the grid, and style capture falling back from 0.599 to 0.591. This
is a sign of overfitting.

**No near-copies** among the 512 generated images: nearest-neighbor similarity peaks at
0.900, below the 0.95 threshold. The trend is still visible — it rises with rank and steps —
but the model learns a style, not images.

**Style comes at the cost of diversity.** It drops from 0.266 (base model) to ~0.22 as soon
as the LoRA is applied, in every configuration.

### Effect of data quality

With the same rank and steps (8 / 1000), sorting the images and reviewing the captions
reverses the result:

| | Style capture as the scale increases |
|---|---|
| 19 unsorted images, identical captions (200 steps) | 0.533 → 0.505 — **decreasing** |
| 39 sorted images, 39 distinct captions (1000 steps) | 0.517 → 0.616 — **increasing** |

This is the clearest result of the project: work on the data matters more than the choice
of hyperparameters.

## Team

Group project (EMSI, 5IASD): [Mohamed Lemine Ould Cheikh El Moustaphe](https://github.com/MohamedLemine1x) and [Aymen Nadir](https://github.com/aymennadir).
Original repository: [MohamedLemine1x/lora-zellige-textuel](https://github.com/MohamedLemine1x/lora-zellige-textuel).

## Working rules

- No data or weights in Git (`.gitignore` takes care of it).
- Regular, explicit commits; tasks assigned through issues.
- A single concept in the image set, no names of living artists, license checked for
  every image (`docs/ETHIQUE.md`).
