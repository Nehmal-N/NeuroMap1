# NeuroMap1

## An Explainable Deep Learning System for Brain Tumour Classification, Segmentation and Quantitative Analysis

## Project Overview

NeuroMap1 is a deep learning-based medical image analysis
system designed to support the analysis of brain Magnetic
Resonance Imaging (MRI) images.

The system integrates brain tumour classification,
segmentation, explainable AI and quantitative analysis
into a unified application.

## Objectives

- Classify brain MRI images into four categories.
- Segment the tumour region using MLU-Net.
- Generate Grad-CAM heatmaps for model explainability.
- Extract quantitative measurements from tumour masks.
- Integrate all four modules into a Streamlit application.

## Project Modules

### Module 1: Brain Tumour Classification

A MobileNet-based deep learning model will classify
brain MRI images into four categories:

- Glioma
- Meningioma
- Pituitary tumour
- No tumour

### Module 2: Brain Tumour Segmentation

An MLU-Net model will be trained using MRI images
and their corresponding ground truth masks to
identify and segment tumour regions.

### Module 3: Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM)
will be used to generate heatmaps highlighting the
image regions that influence classification predictions.

### Module 4: Quantitative Analysis

The predicted segmentation mask will be processed
using OpenCV and NumPy to calculate:

- Tumour pixel area
- Tumour percentage relative to the image
- Bounding-box width and height
- Tumour perimeter

## Dataset

BRISC (Brain Tumor Classification and Segmentation)
dataset will be used for model development.

The dataset provides labelled MRI images for
classification and paired images and masks
for segmentation.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming |
| TensorFlow / Keras | Deep learning |
| MobileNet | Classification |
| MLU-Net | Segmentation |
| Grad-CAM | Explainable AI |
| OpenCV | Image processing |
| NumPy | Numerical analysis |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| Google Colab | Model development and training |
| Google Drive | Dataset and model storage |
| GitHub | Version control |
| Streamlit | User interface |
| VS Code | Application integration |

## System Workflow

1. Upload brain MRI image.
2. Perform image preprocessing.
3. Predict tumour class using MobileNet.
4. Generate tumour mask using MLU-Net.
5. Generate Grad-CAM heatmap.
6. Calculate quantitative measurements.
7. Display results through Streamlit.

## Evaluation Metrics

### Classification

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Segmentation

- Dice coefficient
- Intersection over Union (IoU)

## Planned Repository Structure

    NeuroMap1/
    ├── notebooks/
    │   ├── 01_classification/
    │   ├── 02_segmentation/
    │   ├── 03_gradcam/
    │   └── 04_quantitative_analysis/
    ├── src/
    ├── streamlit_app/
    ├── results/
    ├── documentation/
    ├── daily_progress/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Base Paper

Efficient Deep Learning Architectures for Brain
Tumor Diagnosis: A Comparative Study of Xception,
MobileNet, MLUNet and DeepLabs.

Authors: B. P. Pradeep Kumar, Pramod K. B. Rangaiah
and Robin Augustine.

Preprint:
https://ssrn.com/abstract=5334331

## Project Progress

- [x] GitHub repository creation
- [x] Google Drive setup
- [ ] Dataset preparation
- [ ] Classification module
- [ ] Segmentation module
- [ ] Grad-CAM module
- [ ] Quantitative analysis module
- [ ] Streamlit integration
- [ ] Final testing and evaluation

## Project Status

Under Development

## Disclaimer

This project is developed for academic and research
purposes only. It is not a clinically validated
medical diagnostic system.
