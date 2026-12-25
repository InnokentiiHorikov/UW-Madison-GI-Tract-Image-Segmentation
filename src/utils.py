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

import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import torchio as tio
import tqdm


def generate_stage1_onehot(
    unet: torch.nn.Module,
    subjects_dataset: tio.SubjectsDataset,  
    dev: str = 'cpu',
    patch_size: tuple[int, int, int] = (128, 128, 96),
    patch_overlap: tuple[int, int, int] = (32, 32, 24),
    patch_batch_size: int = 2,
    threshold: float = 0.5,
) -> list[torch.Tensor]:

  unet.to(dev)
  unet.eval()

  device_type = torch.device(dev).type
  use_amp = device_type == 'cuda'

  saved_tensors = []

  with torch.no_grad():
    for idx, subject in enumerate(
        tqdm.tqdm(subjects_dataset, desc='Stage 1 Inference')
    ):
      grid_sampler = tio.GridSampler(
          subject, patch_size=patch_size, patch_overlap=patch_overlap
      )
      patch_loader = DataLoader(grid_sampler, batch_size=patch_batch_size)
      aggregator = tio.GridAggregator(grid_sampler, overlap_mode='hann')

      for patches_batch in patch_loader:
        inputs = patches_batch['image'][tio.DATA].to(dev)
        locations = patches_batch[tio.LOCATION]

        # [B, C, H, W, D] -> [B, C, D, H, W]
        inputs = inputs.permute(0, 1, 4, 2, 3)

        with torch.amp.autocast(device_type, enabled=use_amp):
          preds = torch.sigmoid(unet(inputs))

        # [B, 3, D, H, W] -> [B, 3, H, W, D]
        preds = preds.float().permute(0, 1, 3, 4, 2)
        aggregator.add_batch(preds.cpu(), locations)

      # full_prob имеет форму [3, H, W, D]
      full_prob = aggregator.get_output_tensor()


      onehot_3ch = (full_prob > threshold).to(torch.uint8)

      saved_tensors.append(onehot_3ch)

  return saved_tensors
