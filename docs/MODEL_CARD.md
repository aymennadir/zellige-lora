# Fiche du modèle — Zellige-LoRA

## Description
Adaptateur LoRA entraîné sur Stable Diffusion 1.5, spécialisé sur un domaine visuel
unique (zellige et portes traditionnelles marocaines). Le modèle de base n'est pas
modifié : seules les matrices LoRA des couches d'attention de l'UNet sont entraînées,
soit environ 0,3 % des paramètres.

| Élément | Valeur |
|---|---|
| Modèle de base | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Méthode | LoRA (peft) sur `to_q`, `to_k`, `to_v`, `to_out.0` |
| Rang retenu | **8** (alpha 8) |
| Étapes | **1000** (batch 1 × accumulation 4) |
| Résolution | 512 × 512 |
| Jeu d'entraînement | 39 images libres de droits, dont 31 en entraînement et 8 réservées (voir `data/DATA_CARD.md`) |
| Matériel | Kaggle, Tesla T4 15 Go — 4,16 Go réellement utilisés sur les 12 autorisés |
| Coût | 38,1 min sur Tesla T4, pic de VRAM 4,16 Go, 2,29 s/pas |

## Usage prévu
Génération d'images stylisées pour un travail pédagogique : illustration, prototypage
d'ornements, étude de l'adaptation à faible coût d'un modèle de diffusion.

## Usages exclus
- Attribution des images produites à un artiste ou artisan identifiable.
- Présentation des générations comme des photographies de pièces réelles ou historiques.
- Toute application où une erreur visuelle aurait une conséquence matérielle
  (restauration réelle, documentation patrimoniale, expertise).

## Déclenchement
Le style s'active avec le token `zlg style` dans le prompt. L'intensité se règle au
moment de l'inférence (`cross_attention_kwargs={"scale": s}`) : _s_ ≈ 0,6 à 0,9 en
pratique, 0,0 restituant le modèle de base.

## Évaluation
Voir `results/grille/comparison.md` et `results/grille/comparison.png`.

À l'intensité 0,8 : capture du style 0,589 contre 0,517 pour le modèle de base, respect
du prompt 0,328 contre 0,330 — le style est gagné sans perdre le texte. Le rang 16
n'améliore pas le style (0,589) mais augmente la mémorisation (0,881 contre 0,859).
2000 pas coûtent le double pour +0,010 de style, et se dégradent à forte intensité. Mesures : score CLIP image/prompt (respect du texte),
similarité au centroïde du jeu d'entraînement (capture du style), similarité au plus
proche voisin d'entraînement (mémorisation), diversité intra-prompt, coût GPU.

## Limites
- Un seul concept : les prompts éloignés du domaine perdent le bénéfice de la LoRA.
- La diversité baisse dès que la LoRA s'applique : 0,266 pour le modèle de base,
  ~0,22 à l'intensité conseillée, dans toutes les configurations testées.
- Les prompts sans token déclencheur se dégradent légèrement (0,326 → 0,312) : le
  concept déborde un peu sur les prompts génériques.
- Corpus déséquilibré : 11 des 39 images viennent de la médersa Al-Attarine de Fès.
- Au-delà d'une certaine intensité ou d'un trop grand nombre d'étapes, le style
  écrase le prompt et la diversité s'effondre.
- Les biais du jeu de 20 à 50 images sont directement reproduits.
- Pas d'évaluation humaine à grande échelle ; les scores CLIP ne mesurent pas la
  qualité esthétique.

## Mémorisation
Chaque image générée est comparée par CLIP à l'ensemble des images d'entraînement.
Une similarité ≥ 0,95 est signalée comme quasi-copie et comptée dans
`n_quasi_copies` : un adaptateur présentant des quasi-copies est écarté.

**Résultat mesuré : aucune quasi-copie sur les 512 images générées par la grille.** Le
maximum observé est 0,900 (rang 16 et 2000 pas), contre 0,846 pour le rang 4. La
mémorisation croît donc avec le rang et le nombre de pas sans franchir le seuil — une
raison de plus de préférer le rang 8 à 1000 pas.
