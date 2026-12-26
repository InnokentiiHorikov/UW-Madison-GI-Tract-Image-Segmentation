import numpy as np
import torch
import gc
import yaml
import logging
import os

from pathlib import Path
from typing import Any
from pathlib import Path
import torchio as tio
import yaml
from typing import Any



logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parent.parent


def setup_logger(log_file: str | Path | None = None) -> logging.Logger:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logger



def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "paths" in cfg:
        for key, val in cfg["paths"].items():
            if isinstance(val, list):
                cfg["paths"][key] = [ROOT_DIR / p if not Path(p).is_absolute()
                      else Path(p) for p in val]
            else:
                cfg["paths"][key] = ROOT_DIR / val if not Path(val).is_absolute() else Path(val)
        
    return cfg
  
def empty_cached():
  gc.collect()
  torch.cuda.empty_cache()


def get_devices():
  if torch.cuda.device_count() >= 2:
    dev_1, dev_2 = torch.device('cuda:0'), torch.device('cuda:1')
  elif torch.cuda.is_available():
    dev_1 = dev_2 = torch.device('cuda:0')
  else:
    dev_1 = dev_2 = torch.device('cpu')
  return dev_1, dev_2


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
