from pathlib import Path
import torch
import torch._utils
from torch.utils.data import DataLoader
import torchio as tio
import tqdm

from .PatchLoader import CachedSubjectsDataset

def inference(
    paths_to_low_data: list[str | Path],
    unet_1: torch.nn.Module,
    paths_to_high_data: list[str | Path] | None = None,
    unet_2: torch.nn.Module | None = None,
    is_inference: bool = False,
    patch_size_1: tuple[int, int, int] = (128, 128, 96),
    patch_size_2: tuple[int, int, int] = (128, 128, 96),
    patch_overlap_1: tuple[int, int, int] = (32, 32, 24),
    patch_overlap_2: tuple[int, int, int] = (32, 32, 24),
    patch_batch_size: int = 8,
    threshold: float = 0.5,
) -> list[torch.Tensor]:
  # Автовыбор устройств: разводим стадии по двум GPU, если доступны T4 x2
  if torch.cuda.device_count() >= 2:
    dev_1, dev_2 = torch.device('cuda:0'), torch.device('cuda:1')
  elif torch.cuda.is_available():
    dev_1 = dev_2 = torch.device('cuda:0')
  else:
    dev_1 = dev_2 = torch.device('cpu')

  def _run_stage(
      model: torch.nn.Module,
      dataset,
      device: torch.device,
      patch_size: tuple[int, int, int],
      patch_overlap: tuple[int, int, int],
  ) -> list[torch.Tensor]:
    use_amp = device.type == 'cuda'
    model.to(device).eval()
    results = []
    for subject in tqdm.tqdm(dataset, desc=f'Inference ({device})'):
      grid_sampler = tio.GridSampler(
          subject, patch_size=patch_size, patch_overlap=patch_overlap
      )
      patch_loader = DataLoader(grid_sampler, batch_size=patch_batch_size)
      aggregator = tio.GridAggregator(grid_sampler, overlap_mode='hann')

      for patches_batch in patch_loader:
        inputs = patches_batch['image'][tio.DATA].to(device)
        locations = patches_batch[tio.LOCATION]

        inputs = inputs.permute(0, 1, 4, 2, 3)  # [B, C, D, H, W]
        with torch.amp.autocast(device.type, enabled=use_amp):
          preds = torch.sigmoid(model(inputs))
        preds = preds.float().permute(0, 1, 3, 4, 2)  # [B, 3, H, W, D]
        aggregator.add_batch(preds.cpu(), locations)

      full_prob = aggregator.get_output_tensor()
      results.append((full_prob > threshold).to(torch.uint8))
    return results

  with torch.no_grad():
    first_stage_data = CachedSubjectsDataset(
        paths_to_low_data, inference=is_inference
    )
    first_stage_results = _run_stage(
        unet_1, first_stage_data, dev_1, patch_size_1, patch_overlap_1
    )

    if unet_2 is None or paths_to_high_data is None:
      return first_stage_results

    second_stage_data = CachedSubjectsDataset(
        paths_to_high_data,
        first_stage_results=first_stage_results,
        inference=is_inference,
    )
    second_stage_results = _run_stage(
        unet_2, second_stage_data, dev_2, patch_size_2, patch_overlap_2
    )
    return second_stage_results
