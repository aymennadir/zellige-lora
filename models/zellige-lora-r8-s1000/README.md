# Adaptateur retenu — rang 8, 1000 pas

Seul adaptateur versionné du projet (6,1 Mo) : c'est le livrable, et sa petite taille
est précisément l'argument de LoRA. Les autres runs de la grille restent dans les
sorties Kaggle, non versionnés.

| | |
|---|---|
| Modèle de base | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Rang / alpha | 8 / 8 |
| Pas | 1000 |
| Token déclencheur | `zlg style` |
| Intensité conseillée | **0,8** |
| Entraînement | 38,1 min sur Tesla T4, pic de VRAM 4,16 Go |

Usage :

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("models/zellige-lora-r8-s1000")
image = pipe("a photo of a zlg style tiled wall, geometric star pattern, blue and white",
             cross_attention_kwargs={"scale": 0.8}).images[0]
```

Licence : l'adaptateur hérite des restrictions d'usage **CreativeML Open RAIL-M** du
modèle de base. Voir `docs/MODEL_CARD.md` et `docs/LICENSE_NOTES.md`.
