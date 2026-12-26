import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch


def create_segmentation_gif(
    image_3d: torch.Tensor | np.ndarray,  
    gt_mask_3d: torch.Tensor | np.ndarray, 
    pred_mask_3d: torch.Tensor | np.ndarray,  
    output_gif: str,
    class_names: tuple[str, str, str] = (
        'Large Bowel',
        'Small Bowel',
        'Stomach',
    ),
    slice_step: int = 2,
    fps: int = 8,
):
  if hasattr(image_3d, 'data'):
    image_3d = image_3d.data
  if hasattr(gt_mask_3d, 'data'):
    gt_mask_3d = gt_mask_3d.data
  if hasattr(pred_mask_3d, 'data'):
    pred_mask_3d = pred_mask_3d.data

  img = (
      image_3d.detach().cpu().numpy()
      if torch.is_tensor(image_3d)
      else image_3d
  )
  if img.ndim == 4:
    img = img[0]

  gt = (
      gt_mask_3d.detach().cpu().numpy()
      if torch.is_tensor(gt_mask_3d)
      else gt_mask_3d
  )
  if gt.shape[0] == 4:
    gt = gt[1:]  # отбрасываем канал фона

  pr = (
      pred_mask_3d.detach().cpu().numpy()
      if torch.is_tensor(pred_mask_3d)
      else pred_mask_3d
  )

  # Общий 3D Dice по каждому из 3 классов
  dices_3d = []
  for c in range(3):
    inter = np.logical_and(gt[c] > 0, pr[c] > 0).sum()
    dices_3d.append((2.0 * inter) / (gt[c].sum() + pr[c].sum() + 1e-8))
  mean_dice_3d = float(np.mean(dices_3d))

  # Диапазон Z-срезов, где есть хотя бы один из 3 органов
  any_organ_z = np.where((gt.sum(axis=(0, 1, 2)) + pr.sum(axis=(0, 1, 2))) > 0)[
      0
  ]
  z_start = max(0, any_organ_z[0] - 2) if len(any_organ_z) > 0 else 0
  z_end = (
      min(img.shape[2], any_organ_z[-1] + 3)
      if len(any_organ_z) > 0
      else img.shape[2]
  )

  legend_elements = [
      Patch(facecolor=(0.0, 0.9, 0.3, 0.7), label='TP (True Positive)'),
      Patch(facecolor=(1.0, 0.2, 0.2, 0.7), label='FP (False Positive)'),
      Patch(facecolor=(1.0, 0.8, 0.0, 0.7), label='FN (False Negative)'),
  ]

  frames = []
  for z in range(z_start, z_end, slice_step):
    img_z = img[:, :, z]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), dpi=105)
    fig.patch.set_facecolor('#0d1117')

    for c in range(3):
      ax = axes[c]
      gt_z, pr_z = gt[c, :, :, z] > 0, pr[c, :, :, z] > 0

      tp = np.logical_and(gt_z, pr_z)
      fp = np.logical_and(~gt_z, pr_z)
      fn = np.logical_and(gt_z, ~pr_z)

      tp_sum, fp_sum, fn_sum = tp.sum(), fp.sum(), fn.sum()
      denom = 2 * tp_sum + fp_sum + fn_sum

      if denom > 0:
        s_dice = (2.0 * tp_sum) / denom
        s_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
        s_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
        slice_metrics_str = (
            f'Slice | Dice: {s_dice:.2f} \n Precision: {s_prec:.2f} \n Recall: {s_rec:.2f}'
        )
      else:
        slice_metrics_str = 'Slice | Empty (no organ)'

      overlay = np.zeros((*img_z.shape, 4), dtype=np.float32)
      overlay[tp] = [0.0, 0.9, 0.3, 0.50]  # Зелёный: TP
      overlay[fp] = [1.0, 0.2, 0.2, 0.60]  # Красный: FP
      overlay[fn] = [1.0, 0.8, 0.0, 0.60]  # Жёлтый: FN

      ax.imshow(img_z, cmap='gray')
      ax.imshow(overlay)
      ax.axis('off')
      ax.set_title(
          f'{class_names[c]} (3D Dice: {dices_3d[c]:.3f})\n{slice_metrics_str}',
          color='white',
          fontsize=9.5,
          pad=6,
      )

    fig.suptitle(
        f'3D Cascade nnU-Net Segmentation | Slice {z}/{img.shape[2]} | Mean 3D Dice: {mean_dice_3d:.3f}',
        color='white',
        fontsize=12,
        fontweight='bold',
        y=0.98,
    )
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=3,
        frameon=False,
        labelcolor='white',
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.86], pad=0.4)
    fig.canvas.draw()

    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    frames.append(frame)
    plt.close(fig)

  imageio.mimsave(output_gif, frames, fps=fps, loop=0)
  print(
      f'GIF saved in {output_gif} ({len(frames)} frames, Mean 3D Dice: {mean_dice_3d:.4f})'
  )
