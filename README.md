### BRIEF EXPLANATION 

The purpose of this model is to detect and segment the stomach, large bowel, and small bowel from 3D MRI scans. A 3D Cascade nnU-Net architecture was chosen due to its strong segmentation accuracy and ability to capture volumetric spatial context across adjacent MRI slices.
Based on the **3D U-Net Cascade** architecture introduced in [nnU-Net: Automated Design of Deep Learning Methods for Biomedical Image Segmentation (Isensee et al.)]([https://arxiv.org](https://arxiv.org/abs/1904.08128)) and [nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation(Isensee et al.)]([https://arxiv.org](https://arxiv.org/abs/1809.10486)).


For detailed analysis you should read EDA-notebook from kaggle: - https://www.kaggle.com/code/dschettler8845/uwm-gi-tract-image-segmentation-eda; for brief analysis - analysis.ipynb

For training model you should open trainmodel.ipynd

### Results 
![3D Cascade Segmentation Demo](/assets/segmentation_demo_3classes.gif)

### Example of scans
![alt text](https://github.com/InnokentiiHorikov/UW-Madison-GI-Tract-Image-Segmentation/blob/main/images/360_310_scancs.png "scanc 360x310 1")

### Result
![alt text](https://github.com/InnokentiiHorikov/UW-Madison-GI-Tract-Image-Segmentation/blob/main/images/__results___58_0.png "result")
