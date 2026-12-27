### BRIEF EXPLANATION 

The purpose of this model is to detect and segment the stomach, large bowel, and small bowel from 3D MRI scans. A 3D Cascade nnU-Net architecture was chosen due to its strong segmentation accuracy and ability to capture volumetric spatial context across adjacent MRI slices.

Based on the **3D U-Net Cascade** architecture introduced in 
* [nnU-Net: Automated Design of Deep Learning Methods for Biomedical Image Segmentation (Isensee et al.)](https://arxiv.org/abs/1904.08128) 
* [nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation(Isensee et al.)](https://arxiv.org/abs/1809.10486).

### Results 
![3D Cascade Segmentation Demo](/assets/segmentation_demo_3classes.gif)

### Key Engineering Decisions

* **Zero-Padding Volumetric Assembly:** Image shapes across all scan days within each patient case are identical, so no spatial padding is required when preprocessing the data for the model.

*  **Standardized Voxel Spacing `(1.5, 1.5, 3.0)` mm:**: Resampled all volumes to (1.5, 1.5, 3.0) mm—the prevailing spacing across the dataset—without per-slice spacing checks, as resolution is already uniform across all slices within each subject.

* **Power-Smoothed Loss Weights:** Used power-scaled inverse-frequency weights (`(1 / p)^α`) instead of raw inverse frequencies because all foreground classes exceed `0.1%` of total voxels (`~0.3%–0.7%`) and have similar mean/median statistics.

* **Disk-Backed Lazy Loading (`CachedSubjectsDataset`):**: Implemented on-demand lazy loading of preprocessed 3D volumes from disk instead of keeping the entire dataset in RAM, preventing out-of-memory (OOM) crashes when scaling to full-resolution volumetric MRI scans.

* **3D Patch Size `(128, 128, 96)`:**  A patch size of (128, 128, 96) was chosen because it covers >25% of the largest low-resolution volume (following the nnU-Net global context heuristic) while matching the exact dimensions of the smallest low-resolution subject in the dataset.

* **Reproducible Patient-Level Split:** Used a fixed random seed for group-based splitting to keep foreground class distributions nearly identical across the training and validation sets while strictly preventing patient-level data leakage.

| Class | Train Slices (%) | Validation Slices (%) | Max Difference (%) |
| :--- | :---: | :---: | :---: |
| **No Label (Empty)** | 56.98% | 56.25% | 0.73% |
| **Stomach** | 22.33% | 23.03% | 0.69% |
| **Large Bowel** | 36.68% | 35.85% | 0.83% |
| **Small Bowel** |  28.96% | 30.25% | 1.29% |


### Further Improvments 

* **Richer 3D Data Augmentations:** Incorporate additional intensity and spatial augmentations (such as additive Gaussian noise, Gaussian blur, and elastic deformations and other augmentations mentioned in the paper) to improve robustness against scanner noise and anatomical variability.
* **Median-Based Loss Weighting:** Replace mean foreground voxel proportions with **median** proportions when computing inverse-frequency loss weights to prevent outlier scan volumes from skewing class weighting.
* **3D Connected-Component Post-Processing:** Apply 3D connected-component analysis (`scipy.ndimage.label`) to suppress small, isolated false-positive islands on peripheral Z-slices without affecting main anatomical structures.
* **End-to-End CLI Inference Pipeline**: Extend the existing preprocessing and cascade inference modules with CLI mode flags (e.g., --mode infer) to run full volumetric segmentation directly on raw, uncached MRI scans out of the box.
