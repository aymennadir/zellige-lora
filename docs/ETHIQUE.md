# Ethical considerations

## Provenance and licenses
The dataset consists only of images under CC0, public domain, CC BY or CC BY-SA, or
photographs taken by the team. The collection script rejects any other license and records
the author, license and URL in `data/raw/credits.csv`. Attributions are included in the
report.

## Respect for creators
The project targets a traditional ornamental repertoire, not the style of a living artist,
and no artist's name is used as a token or in a prompt. The token is an arbitrary
identifier (`zlg style`). This distinction is deliberate: specializing a model on the
identifiable work of a living person without their consent would be appropriation, even
with publicly accessible images.

Zellige is a living craft. A model that produces imitations of it at no cost can devalue
the work of artisans; the project remains educational, and the images are not sold and are
labeled as synthetic.

## Memorization and privacy
With 20 to 50 images, the main risk is that the adapter reproduces a training image rather
than a style. This is measured (nearest-neighbor similarity) and near-copies are reported.
Images containing identifiable people are removed during the review.

## Transparency
Every image shared (demo, report, defense) is presented as AI-generated, along with the
base model, the LoRA rank and the scale used.

## Risks of misuse
A model of this kind can be used to produce fake heritage items or fake photographs of
historical objects. The project limits this risk by staying within an ornamental domain,
documenting the excluded uses in the model card, and not distributing weights presented as
reproducing a specific real work.

## Footprint
The LoRA approach was chosen partly for its cost: about 0.3% of the parameters trained, and
a few dozen GPU minutes per experiment compared with several GPU days for full retraining.
The duration and VRAM of each run are measured and reported.
