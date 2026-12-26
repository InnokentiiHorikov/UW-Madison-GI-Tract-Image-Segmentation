### BRIEF EXPLANATION 

The purpose of this model is to detect and segment the stomach, large bowel, and small bowel from 3D MRI scans. A 3D Cascade nnU-Net architecture was chosen due to its strong segmentation accuracy and ability to capture volumetric spatial context across adjacent MRI slices.

Based on the **3D U-Net Cascade** architecture introduced in [nnU-Net: Automated Design of Deep Learning Methods for Biomedical Image Segmentation (Isensee et al.)](https://arxiv.org/abs/1904.08128) and [nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation(Isensee et al.)](https://arxiv.org/abs/1809.10486).

### Results 
![3D Cascade Segmentation Demo](/assets/segmentation_demo_3classes.gif)

### Key Engineering Decisions

* Image shapes across all scan days within each patient case are identical, so no spatial padding is required when preprocessing the data for the model.

*  (1.5, 1.5, 3.0) mm: Resampled all volumes to (1.5, 1.5, 3.0) mm—the prevailing spacing across the dataset—without per-slice spacing checks, as resolution is already uniform across all slices within each subject.

* Backed Lazy Loading (CachedSubjectsDataset): Implemented on-demand lazy loading of preprocessed 3D volumes from disk instead of keeping the entire dataset in RAM, preventing out-of-memory (OOM) crashes when scaling to full-resolution volumetric MRI scans.

* A patch size of (128, 128, 96) was chosen because it covers >25% of the largest low-resolution volume (following the nnU-Net global context heuristic) while matching the exact dimensions of the smallest low-resolution subject in the dataset.

* Used a fixed random seed for group-based splitting to keep foreground class distributions nearly identical across the training and validation sets while strictly preventing patient-level data leakage.

### Further Improvments 


