import os
from pathlib import Path
import torch
import torchio as tio
from concurrent.futures import ProcessPoolExecutor, as_completed
from torch.utils.data import DataLoader, Dataset
import tqdm

from utils import *

def getting_tio_subjects(obj_dir: list[str | Path, str | Path]
                         ) -> list[tio.Subject]:

    image_dir, mask_dir = Path(obj_dir[0]), Path(obj_dir[1])

    

    images, masks = sorted(image_dir.iterdir()), \
                    sorted(mask_dir.iterdir())
    
    tio_subjects = [tio.Subject(image=  tio.ScalarImage(image),
                                        mask=tio.LabelMap(mask)) 
                            for image, mask in zip(images, masks)]
    return tio_subjects


_COMMON_PROCESS = None
_FULL_RESAMPLER = None
_LOW_RESAMPLER = None

def _init_workers(full_resample_params, low_resample_params):
    torch.set_num_threads(1)
    global _COMMON_PROCESS, _FULL_RESAMPLER, _LOW_RESAMPLER
    
    _COMMON_PROCESS = tio.Compose([tio.ToCanonical(),
                                          tio.ZNormalization()])

    _FULL_RESAMPLER  = tio.Compose([tio.Resample(full_resample_params,
                                         image_interpolation = 'bspline',
                                         label_interpolation = 'linear'),
                                         tio.EnsureShapeMultiple(32, method='pad')])
   
    _LOW_RESAMPLER   = tio.Compose([tio.Resample(low_resample_params,
                                         image_interpolation = 'bspline',
                                         label_interpolation = 'linear'),
                                         tio.EnsureShapeMultiple(32, method='pad')])
   
 
def _process_single_subject(args):
    idx, subject, full_cache_path, low_cache_path = args
    full_file_out = full_cache_path / f"subj_{idx:04d}.pt"
    low_file_out = low_cache_path / f"subj_{idx:04d}.pt"

    if not (full_file_out.exists() and low_file_out.exists()):
    

        subject = _COMMON_PROCESS(subject)
        
        subject['mask'] = tio.LabelMap(tensor=subject['mask'].data.float(),
                                               affine=subject['mask'].affine)
               
        subject_full = _FULL_RESAMPLER(subject)
        subject_low = _LOW_RESAMPLER(subject)
        subject_full['mask'].set_data((subject_full['mask'].data > 0.5).to(torch.uint8))
        subject_low['mask'].set_data((subject_low['mask'].data > 0.5).to(torch.uint8))
               
             
        torch.save({
           "image": subject_full["image"][tio.DATA].to(torch.float32),
           "mask": subject_full["mask"][tio.DATA].to(torch.uint8),
           "affine": subject_full["image"].affine
           }, full_file_out)
           
        torch.save({
           "image": subject_low["image"][tio.DATA].to(torch.float32),
           "mask": subject_low["mask"][tio.DATA].to(torch.uint8),
           "affine": subject_low["image"].affine
           }, low_file_out)

    return full_file_out, low_file_out
    
def prepare_and_cache_subjects(subjects_list: list[tio.Subject],
                               full_cache_dir: str | Path,
                               low_cache_dir: str | Path, 
                               full_resample_params: tuple[float, float, float],
                               low_resample_params: tuple[float, float, float],
                               num_workers: int | None = None) -> list[list[Path]]:
  
    full_cache_path, low_cache_path = Path(full_cache_dir), Path(low_cache_dir)
    full_cache_path.mkdir(parents=True, exist_ok=True)
    low_cache_path.mkdir(parents=True, exist_ok=True)
   
    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 4) - 2)

    tasks = [
        (idx, subj, full_cache_path, low_cache_path)
        for idx, subj in enumerate(subjects_list)
    ]

    saved_full_files, saved_low_files = [None] * len(subjects_list), \
                                        [None] * len(subjects_list)

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_workers,
        initargs=(full_resample_params, low_resample_params),) as executor:
        future_to_idx = {
            executor.submit(_process_single_subject, task): task[0]
            for task in tasks}

        for future in tqdm.tqdm(
            as_completed(future_to_idx),
            total=len(tasks),
            desc=f"Caching files ({num_workers} workers)...",
        ):
            idx = future_to_idx[future]
            saved_full_files[idx], saved_low_files[idx]  = future.result()  # сохраняем строгий исходный порядок индексов

    return [saved_full_files, saved_low_files]



class CachedSubjectsDataset(Dataset):

    def __init__(self, cached_files: list[Path], transform=None, 
                 first_stage_results: list | None = None):
        self.cached_files = cached_files
        self.transform = transform
        self.first_stage_results = first_stage_results
      
    def __len__(self):
        return len(self.cached_files)

    def _load_subject(self, index: int) -> tio.Subject:
        data = torch.load(self.cached_files[index], weights_only=False)

        bg_channel = (data['mask'].sum(dim=0, keepdim=True) == 0).to(data['mask'])
        data['mask'] = torch.cat([bg_channel, data['mask']], dim=0)  

        if self.first_stage_results:
          pred = self.first_stage_results[index].to(data['image'].dtype)
          if pred.shape[1:] != data['image'].shape[1:]:
            pred = F.interpolate(pred.unsqueeze(0), size = data['image'].shape[1:],
                                 mode="nearest").squeeze(0)
          data['image'] = torch.cat([data['image'], pred], dim = 0)  
        
        return tio.Subject(
            image=tio.ScalarImage(tensor=data["image"], affine=data['affine']),
            mask=tio.LabelMap(tensor=data["mask"], affine=data['affine']),
        )
    
    def dry_iter(self):
        sample = self._load_subject(0)
        for _ in range(len(self)):
            yield sample
        
    def __getitem__(self, index: int) -> tio.Subject:
        subject = self._load_subject(index)
        if self.transform is not None:
            subject = self.transform(subject)
        return subject



def build_loader(
    cached_files: list[Path],
    patch_size=(64, 64, 64),
    first_stage_results: list | None = None,
    valid: bool = False,
    label_probabilities: list[float],
    transform: tio.Transform | None = None, 
    samples_per_volume=8,
    max_queue_length=64,
    batch_size=2,
    num_workers=2,
    
) -> DataLoader:



    dataset = CachedSubjectsDataset(cached_files, transform=transform, first_stage_results = first_stage_results)


    if not valid: 
      label_probabilities = compute_sampler_probs(label_probabilities)
      
      sampler = tio.data.LabelSampler(
          patch_size=patch_size,
          label_name="mask",
          label_probabilities=label_probabilities,
      )
    else: 
        sampler = tio.data.UniformSampler(
          patch_size=patch_size,
      )

    

    patches_queue = tio.Queue(
        subjects_dataset=dataset,
        max_length=max_queue_length,
        samples_per_volume=samples_per_volume,
        sampler=sampler,
        num_workers=num_workers,
        shuffle_subjects=True,
        shuffle_patches=True,
    )

   
    return tio.SubjectsLoader(patches_queue, batch_size=batch_size,
                      num_workers=0, pin_memory=True)


def gpu_augment_batch(images: torch.Tensor, masks: torch.Tensor):

    for dim in (2, 3, 4):  
        if torch.rand(1, device=images.device) < 0.5:
            images = torch.flip(images, dims=[dim])
            masks = torch.flip(masks, dims=[dim])
    return images, masks


