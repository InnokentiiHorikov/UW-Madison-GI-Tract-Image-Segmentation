import torchio as tio 
from torch import Generator


def creating_patch_loader(object_path: str,
                          label_path: str,
                          patch_size: (int, int, int),
                          seed: int = 42) -> torchio.SubjectLoader():
    objects, masks = sorted(os.path.join(object_path, path) for path in os.listdir(object_path)), \
                             sorted(os.path.join(label_path, path) for path in os.listdir(label_path))

    tio_subjects = [tio.Subject(image=tio.ScalarImage(objects),
                segmentation=tio.LabelMap(masks)) 
                for object_path, label_path in zip(objects, masks)]

    #transform = tio.Compose([FixingAxes()])

    subjects_dataset = tio.SubjectsDataset(tio_subjects, 
                                             transform = transform)

    queue = tio.Queue(
                    subjects_dataset=subjects_dataset,
                    max_length=200,           # Maximum number of patches in the queue
                    samples_per_volume=10,    # Number of patches extracted per volume per loading
                    sampler=sampler,
                    num_workers=2,            # Number of worker threads for loading
            )    

    g = Generator()
    g.manual_seed(42)        
                           
    patches_loader = tio.SubjectsLoader(
                        queue,
                        batch_size=8,
                        shuffle=True,          # Enables shuffling
                        generator=g
                    )
    return patches_loader
                        
