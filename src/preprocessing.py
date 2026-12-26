import torch
import pandas as pd
import cv2
from pathlib import Path
from typing import Any
import numpy as np
import tqdm
import nibabel as nib

def preprocessing_dataset(data: pd.DataFrame,
                           path_to_images: str | Path,
                           path_to_save: str | Path) -> pd.DataFrame:

  grouped_rle = data["segmentation"].to_numpy().reshape(-1, 3)
  trainset = data.iloc[::3].copy().reset_index(drop=True)
  trainset["segmentation"] = list(grouped_rle)
  
  
  trainset['path']     = str(path_to_images)
  trainset['splitted'] = trainset['id'].agg(lambda x: x.split('_'))
  trainset['case']     = trainset['splitted'].agg(lambda x: str(x[0]))
  trainset['day']      = trainset['splitted'].agg(lambda x: str(x[1]))
  trainset['slice']    = trainset['splitted'].agg(lambda x: int(x[3].lstrip('0')))
  
  cases = trainset.case.value_counts(sort = False)
  cases_val, case_iter = cases.index, cases.values
  case_iter = np.insert(case_iter, 0, 0)
  case_iter = np.cumsum(case_iter)
  
  for i in range(1, case_iter.shape[0]):
      
      temp_data = trainset.loc[case_iter[i-1]:case_iter[i]-1]
  
      days = temp_data.day.value_counts(sort = False)
      day_val, day_iter = days.index, days.values
  
      day_iter = np.insert(day_iter, 0, 0)
      day_iter = np.cumsum(day_iter)
  
      for j in range(1, day_iter.shape[0]):
          
          first_idx = case_iter[i-1]+day_iter[j-1]
          second_idx = day_iter[j]+case_iter[i-1]-1
  
          val = '/'+cases_val[i-1]+'/'+cases_val[i-1]+'_'+day_val[j-1]+'/'+'scans/'
          
          trainset['path'].loc[first_idx] +=  val
  
          trainset['segmentation'].loc[first_idx] = trainset['segmentation'].loc[first_idx:second_idx].tolist()

          trainset.drop(trainset.loc[first_idx+1:second_idx].index, 
                 inplace = True)

  Path(path_to_save).parent.mkdir(parents=True, exist_ok=True)
  trainset.reset_index(inplace = True, drop = True)
  trainset.to_parquet(path_to_save, index = False)

  return trainset



def to_3d_object(path: str | Path) -> tuple:
    """
    Output: tuple(torch.Tensor[C(1), D, H, W], list[H, w]),
    normalized across the entire 3D volume and list of pixel spacing
    """
    slice_paths = sorted(Path(path).glob("*.png"))
    volume = np.stack(
        [cv2.imread(str(p), cv2.IMREAD_ANYDEPTH) for p in slice_paths],
        axis=2,
        dtype=np.float32,
    )

    v_min, v_max = volume.min(), volume.max()
    volume = (volume - v_min) / (v_max - v_min + 1e-8)
    volume = np.expand_dims(volume, -1)
    
    pixel_spacing = str(slice_paths[0]).split('/')[-1].replace('.png', "").split('_')[-2:]
    pixel_spacing = list(map(float, pixel_spacing))

    # (H, W, D) -> (H, W, D, C(1))
    return (volume, pixel_spacing)

  


def RLE_masking(rle_arr: np.ndarray | list, 
                shape: tuple[int, int, int, int]) -> np.ndarray:
    """
    Input:
    rle_arr: np.ndarray[list[str | None]] | list[list[str | None]]
    shape: tuple[height, width, depth, n_classes]
    
    Ouput:
    np.array[3, Depth, Width, Height] of RLE masks
    for original(not transformed) 3D Object"
    """
    height, width, depth, n_classes = shape
    RLE = np.zeros(shape,
                      dtype = np.uint8)

    flat_slice = np.zeros(height*width, dtype = np.uint8)

    for d_idx in range(depth):
        for c_idx in range(n_classes):
          
            if pd.isna(rle_arr[d_idx][c_idx]):
                continue
                  
            rle = np.fromstring(rle_arr[d_idx][c_idx],
                                dtype = np.int32, sep = ' ')
            starts, lenghts = rle[::2] - 1, rle[1::2]

            for start, length in zip(starts, lenghts):
              flat_slice[start:start+length] = 1

            RLE[:, :, d_idx, c_idx] = flat_slice.reshape(height, width)
            flat_slice.fill(0)

    return RLE 



def tensor_to_gz(data: pd.DataFrame, 
                 file_dir: tuple[str | Path, str | Path], 
                 compress: tuple | None = None) -> None:
    
    obj_dir, masks_dir = Path(file_dir[0]), Path(file_dir[1])
    obj_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    extending_pixel_spacing = [3., 1.]
    n = data.shape[0] 
    
    for idx in tqdm.tqdm(range(n),
                         desc ="Converting objects and labels into niftiImage"):
        
        item = data.iloc[idx]

        file_name = f"{item['case']}_{item['day']}.nii.gz"
  
        if (Path(obj_dir / file_name).exists() and \
            Path(masks_dir / file_name).exists()):
          continue
        
        object_3d, pixel_spacing = to_3d_object(item['path'])
        pixel_spacing.extend(extending_pixel_spacing)

        affine = np.diag(pixel_spacing)
                
        height, width, depth = object_3d.shape[:-1]
        
        masks = RLE_masking(item['segmentation'], 
                                 (height, width, depth, 3))
        
        if compress:
            object_3d = object_3d[::compress[0], ::compress[1], :, :]
            masks     = masks[::compress[0], ::compress[1], :, :]
            

        object_3d, masks = nib.Nifti1Image(object_3d, affine), \
                           nib.Nifti1Image(masks, affine)
        
        
        nib.save(object_3d, obj_dir / file_name)
        nib.save(masks, masks_dir / file_name)

