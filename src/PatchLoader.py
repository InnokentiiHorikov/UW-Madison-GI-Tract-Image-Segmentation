import os
from pathlib import Path
import torch
import torchio as tio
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


def prepare_and_cache_subjects(subjects_list: list[tio.Subject],
                               full_cache_dir: str | Path,
                               low_cache_dir: str | Path, 
                               full_resample_params: tuple[float, float, float],
                               low_resample_params: tuple[float, float, float]) -> list[list[Path]]:
  
   full_cache_path, low_cache_dir = Path(full_cache_dir), Path(low_cache_dir)
   full_cache_path.mkdir(parents=True, exist_ok=True)
   low_cache_dir.mkdir(parents=True, exist_ok=True)
  
   resampler_full_resol = tio.Compose([tio.Resample(full_resample_params,
                                         image_interpolation = 'bspline',
                                         label_interpolation = 'linear'),
                                         tio.EnsureShapeMultiple(32, method='pad')])
   
   
   resampler_low_resol = tio.Compose([tio.Resample(low_resample_params,
                                       image_interpolation = 'bspline',
                                       label_interpolation = 'linear'),
                                       tio.EnsureShapeMultiple(32, method='pad')]) 
                                      
   
   saved_full_files, saved_low_files = [], []
   common_preprocess = tio.Compose([tio.ToCanonical(), tio.ZNormalization()])
  
   for idx, subject in tqdm.tqdm(enumerate(subjects_list),
     total = len(subjects_list),
     desc = "Caching files..."):
     full_file_out = full_cache_path / f"subj_{idx:04d}.pt"
     low_file_out = low_cache_dir / f"subj_{idx:04d}.pt" 
     
     if not (full_file_out.exists() and low_file_out.exists()):
    
       subject = common_preprocess(subject)
       
       subject['mask'] = tio.LabelMap(tensor=subject['mask'].data.float(),
       affine=subject['mask'].affine)
       
       subject_full = resampler_full_resol(subject)
       subject_low = resampler_low_resol(subject)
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
     
     
     saved_full_files.append(full_file_out), saved_low_files.append(low_file_out)
   return [saved_full_files, saved_low_files]

class CachedSubjectsDataset(Dataset):

    def __init__(self, cached_files: list[Path], transform=None):
        self.cached_files = cached_files
        self.transform = transform
    
    def __len__(self):
        return len(self.cached_files)

    def _load_subject(self, index: int) -> tio.Subject:
        data = torch.load(self.cached_files[index], weights_only=False)

        bg_channel = (data['mask'].sum(dim=0, keepdim=True) == 0).to(data['mask'])
        data['mask'] = torch.cat([bg_channel, data['mask']], dim=0)  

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
    label_probabilities: list[float],
    patch_size=(64, 64, 64),
    transform: tio.Transform | None = None, 
    samples_per_volume=8,
    max_queue_length=32,
    batch_size=4,
    num_workers=2,
) -> DataLoader:



    dataset = CachedSubjectsDataset(cached_files, transform=transform)

    label_probabilities = compute_sampler_probs(label_probabilities)

    sampler = tio.data.LabelSampler(
        patch_size=patch_size,
        label_name="mask",
        label_probabilities=label_probabilities,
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


