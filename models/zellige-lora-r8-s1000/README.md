# Selected adapter — rank 8, 1000 steps

The only versioned adapter in the project (6.1 MB): this is the deliverable, and its small
size is precisely the point of LoRA. The other runs of the grid remain in the Kaggle
outputs, not versioned.

| | |
|---|---|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Rank / alpha | 8 / 8 |
| Steps | 1000 |
| Trigger token | `zlg style` |
| Recommended scale | **0.8** |
| Training | 38.1 min on a Tesla T4, peak VRAM 4.16 GB |

Usage:

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("models/zellige-lora-r8-s1000")
image = pipe("a photo of a zlg style tiled wall, geometric star pattern, blue and white",
             cross_attention_kwargs={"scale": 0.8}).images[0]
```

License: the adapter inherits the **CreativeML Open RAIL-M** usage restrictions of the base
model. See `docs/MODEL_CARD.md` and `docs/LICENSE_NOTES.md`.
