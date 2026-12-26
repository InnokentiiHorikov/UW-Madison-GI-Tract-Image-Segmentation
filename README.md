### BRIEF EXPLANATION 

The purpose of this model is to detect and segment the stomach, large bowel, and small bowel from 3D MRI scans. A 3D Cascade nnU-Net architecture was chosen due to its strong segmentation accuracy and ability to capture volumetric spatial context across adjacent MRI slices.

Based on the **3D U-Net Cascade** architecture introduced in [nnU-Net: Automated Design of Deep Learning Methods for Biomedical Image Segmentation (Isensee et al.)](https://arxiv.org/abs/1904.08128) and [nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation(Isensee et al.)](https://arxiv.org/abs/1809.10486).

### Results 
![3D Cascade Segmentation Demo](/assets/segmentation_demo_3classes.gif)

### Key Engineering Decisions


*(1.5, 1.5, 3.0) mm was chosen as the standardized voxel spacing because it is the prevailing spacing across the dataset.

* **Disk-Backed Lazy Loading (CachedSubjectsDataset): Implemented on-demand lazy loading of preprocessed 3D volumes from disk instead of keeping the entire dataset in RAM, preventing out-of-memory (OOM) crashes when scaling to full-resolution volumetric MRI scans.
