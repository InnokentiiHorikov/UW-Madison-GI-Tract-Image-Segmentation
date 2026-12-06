import numpy as np
import torch
import gc
from pathlib import Path
from typing import Any
import yaml

def empty_cached():
  gc.collect()
  torch.cuda.empty_cache()

  
def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sampler_probs(organ_medians: list[float],
                          bg_prob: float = 0.15) -> dict[int, float]:
    props = np.asarray(organ_medians, dtype=np.float64)
    inv_weights = 1.0 / props
    organ_probs = (1.0 - bg_prob) * (inv_weights / inv_weights.sum())
    return {0: bg_prob, **{i + 1: float(p) for i, p in enumerate(organ_probs)}}


def compute_loss_weights(organ_medians: list[float],
                         power: float = 0.5) -> tuple[torch.Tensor,
                                                      torch.Tensor]:
    props = np.asarray(organ_medians, dtype=np.float32)
    dice_w = np.power(1.0 / props, power)
    dice_w = dice_w / dice_w.mean()

    pos_w = np.power((1.0 - props) / props, power)
    return torch.from_numpy(dice_w), torch.from_numpy(pos_w)

