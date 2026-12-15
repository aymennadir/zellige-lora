# Réflexion éthique

## Provenance et licences
Le jeu est constitué uniquement d'images sous CC0, domaine public, CC BY ou CC BY-SA,
ou de photographies prises par l'équipe. Le script de collecte rejette toute autre
licence et consigne auteur, licence et URL dans `data/raw/credits.csv`. Les attributions
sont reportées dans le rapport.

## Respect des créateurs
Le projet cible un répertoire ornemental traditionnel, pas le style d'un artiste vivant,
et aucun nom d'artiste n'est utilisé comme token ni comme prompt. Le token est un
identifiant arbitraire (`zlg style`). Cette distinction est volontaire : spécialiser un
modèle sur la production identifiable d'une personne vivante sans son accord serait
une appropriation, même avec des images accessibles publiquement.

Le zellige est un artisanat vivant. Un modèle qui en produit des imitations à coût nul
peut dévaloriser le travail des artisans ; le projet reste pédagogique, les images ne
sont pas commercialisées et sont signalées comme synthétiques.

## Mémorisation et vie privée
Avec 20 à 50 images, le risque principal est que l'adaptateur restitue une image
d'entraînement plutôt qu'un style. Il est mesuré (similarité au plus proche voisin) et
les quasi-copies sont rapportées. Les images comportant des personnes identifiables
sont écartées à la relecture.

## Transparence
Toute image diffusée (démo, rapport, soutenance) est annoncée comme générée par IA et
accompagnée du modèle de base, du rang LoRA et de l'intensité utilisée.

## Risques de mésusage
Un modèle de ce type peut servir à produire de faux éléments patrimoniaux ou de fausses
photographies d'objets historiques. Le projet limite ce risque en restant sur un domaine
ornemental, en documentant les usages exclus dans la fiche du modèle, et en ne diffusant
pas de poids présentés comme reproduisant une œuvre réelle précise.

## Empreinte
L'approche LoRA est choisie en partie pour son coût : environ 0,3 % des paramètres
entraînés, quelques dizaines de minutes de GPU par expérience contre plusieurs
jours-GPU pour un réentraînement complet. Les durées et la VRAM de chaque run sont
mesurées et reportées.
