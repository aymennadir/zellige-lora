# Data card

To be completed as the collection progresses. No images are versioned in Git: only
`credits.csv` is, and it is enough to rebuild the dataset.

## Dataset identity
| Item | Value |
|---|---|
| Domain / concept | zellige and traditional Moroccan doors (a single concept) |
| Trigger token | `zlg style` |
| Number of images kept | **39** (24 rejected during sorting) |
| Held out for generalization | **8** (31 for training) |
| Resolution | 512 × 512, center crop |
| Sources | Wikimedia Commons, Openverse, photographs taken by the team |

## Rebuilding the dataset
```bash
python data/download_commons.py --category "Zellij" --limit 30
python data/download_commons.py --search "moroccan carved wooden door ornament" --limit 12
python src/prepare_dataset.py
```

## Licenses
Only CC0, public domain, CC BY and CC BY-SA are accepted; the script automatically rejects
everything else. The author, license and URL of each image are in
`data/raw/credits.csv` (columns `file, title, author, license, license_code, source_url, query`).

CC BY-SA images require derivative works to be shared under the same license: this must be
mentioned in the report if the dataset contains any.

Many "obvious" Commons categories are empty and only contain subcategories:
`Category:Zellige` returns no files, while `Category:Zellij` is the populated one. The
script therefore goes down into subcategories (`--depth`, 2 by default), and
`--find-categories <term>` lists the candidates.

## Filtering applied
- minimum side of 512 px;
- near-duplicates removed with a perceptual hash (dHash, Hamming distance ≤ 6);
- manual review: off-topic, blurry, watermarked, identifiable people present.

Rejected images are **moved** to `data/raw_rejected/`, never deleted: the sorting remains
verifiable and reversible. The geographic categories on Commons (`Zellij in Algeria`, for
example) return many Orientalist paintings and street scenes with people: prefer
`Zellij in Morocco` and its subcategories by city, which are much more consistent.

## Captions
Identical captions prevent the model from separating the style (carried by the token) from
the content. `src/captions_from_titles.py` produces a varied first draft from the Wikimedia
titles (medium, place), without a GPU; `src/caption.py` offers a BLIP-based variant. Both
need a review.

## Known limitations
- **Imbalance by monument**: 11 of the 39 images come from the Al-Attarine madrasa in Fez.
  It is the best photographed corpus under a free license, but the model may learn "that
  particular wall" as much as "zellige".
- **Framing**: 29 of the 39 images are architectural views where zellige only fills a band;
  only 10 are close-ups of patterns. The captions now make this distinction, but cropping
  patches from the tiled areas remains the main possible improvement.
- **Provenance**: Fez and Meknes dominate, with a few pieces from Tlemcen.
- **Uneven quality**: lighting, sharpness and white balance vary widely from one photograph
  to another.

These biases show up in the generated images and are described in the report.
