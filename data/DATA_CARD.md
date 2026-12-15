# Fiche des données

À compléter au fur et à mesure de la collecte. Aucune image n'est versionnée dans Git :
seul `credits.csv` l'est, et il suffit à reconstituer le jeu.

## Identité du jeu
| Élément | Valeur |
|---|---|
| Domaine / concept | zellige et portes traditionnelles marocaines (un seul concept) |
| Token déclencheur | `zlg style` |
| Nombre d'images retenues | **39** (24 écartées au tri) |
| Réservées pour la généralisation | **8** (31 en entraînement) |
| Résolution | 512 × 512, recadrage centré |
| Sources | Wikimedia Commons, Openverse, photographies de l'équipe |

## Reconstitution
```bash
python data/download_commons.py --category "Zellij" --limit 30
python data/download_commons.py --search "moroccan carved wooden door ornament" --limit 12
python src/prepare_dataset.py
```

## Licences
Seules CC0, domaine public, CC BY et CC BY-SA sont acceptées ; le script rejette
automatiquement le reste. Auteur, licence et URL de chaque image sont dans
`data/raw/credits.csv` (colonnes `file, title, author, license, license_code, source_url, query`).

Les images CC BY-SA imposent le partage à l'identique des œuvres dérivées : à mentionner
dans le rapport si le jeu en contient.

Beaucoup de catégories Commons « évidentes » sont vides et ne contiennent que des
sous-catégories : `Category:Zellige` ne renvoie aucun fichier, c'est `Category:Zellij`
qui est peuplée. Le script descend donc dans les sous-catégories (`--depth`, 2 par
défaut) et `--find-categories <terme>` liste les candidates.

## Filtrage appliqué
- côté minimal 512 px ;
- quasi-doublons écartés par hash perceptuel (dHash, distance de Hamming ≤ 6) ;
- relecture manuelle : hors sujet, flou, filigrane, présence de personnes identifiables.

Les images écartées sont **déplacées** dans `data/raw_rejected/`, jamais supprimées :
le tri reste vérifiable et réversible. Les catégories géographiques de Commons
(`Zellij in Algeria`, par exemple) remontent beaucoup de peintures orientalistes et de
scènes de rue avec personnages : utiliser de préférence `Zellij in Morocco` et ses
sous-catégories par ville, bien plus homogènes.

## Légendes
Des légendes toutes identiques empêchent le modèle de distinguer le style (porté par le
token) du contenu. `src/captions_from_titles.py` produit un premier jet varié à partir
des titres Wikimedia (support, lieu), sans GPU ; `src/caption.py` propose une variante
par BLIP. Les deux demandent une relecture.

## Limites connues
- **Déséquilibre par monument** : 11 des 39 images viennent de la médersa Al-Attarine
  de Fès. C'est le corpus le mieux photographié sous licence libre, mais le modèle
  risque d'apprendre « ce mur-là » autant que « le zellige ».
- **Cadrage** : 29 images sur 39 sont des vues d'architecture où le zellige n'occupe
  qu'un bandeau ; 10 seulement sont des gros plans de motif. Les légendes font
  désormais cette distinction, mais découper des patchs dans les zones carrelées
  reste la principale amélioration possible.
- **Provenance** : Fès et Meknès dominent, avec quelques pièces de Tlemcen.
- **Qualité inégale** : éclairage, netteté et balance des blancs varient fortement
  d'une photographie à l'autre.

Ces biais se retrouvent dans les générations et sont décrits dans le rapport.
