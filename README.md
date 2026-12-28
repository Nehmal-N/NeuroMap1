# NeuroMap1

### An Explainable Deep Learning System for Brain Tumour Classification, Segmentation and Quantitative Analysis

## Abstract

NeuroMap1 is an explainable deep learning framework designed
for the analysis of brain Magnetic Resonance Imaging (MRI)
images. The framework integrates brain tumour classification,
segmentation, visual explainability and quantitative analysis
within a unified system.

The classification module employs a MobileNet-based
architecture, while the segmentation module utilizes
MLU-Net to delineate tumour regions. Gradient-weighted
Class Activation Mapping (Grad-CAM) provides visual
explanations of classification predictions. Quantitative
analysis extracts morphological measurements from predicted
segmentation masks using image processing techniques.

The framework uses the BRISC dataset for model development
and incorporates a Streamlit-based interface for presenting
classification results, segmentation masks, explainability
heatmaps and quantitative measurements.

## Objectives

- Develop a deep learning model for brain tumour classification.
- Identify and segment tumour regions from MRI images.
- Improve model interpretability through Grad-CAM visualization.
- Extract quantitative measurements from predicted tumour masks.
- Integrate all four modules into a unified Streamlit application.

## System Modules

### 1. Brain Tumour Classification

The classification module uses a MobileNet-based deep
learning architecture to categorize brain MRI images
into four classes:

- Glioma
- Meningioma
- Pituitary tumour
- No tumour

The module focuses on efficient feature extraction
and multiclass classification.

### 2. Brain Tumour Segmentation

The segmentation module employs MLU-Net, a multi-level
U-Net-based architecture designed for medical image
segmentation.

MRI images and their corresponding ground truth masks
serve as training inputs for learning pixel-level
tumour boundaries.

The predicted segmentation mask represents the
estimated tumour region.

### 3. Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM)
provides visual explanations of classification
predictions by highlighting image regions that
contribute to the predicted class.

The generated heatmap is overlaid on the original
MRI image to support model interpretability.

### 4. Quantitative Analysis

The quantitative analysis module processes predicted
segmentation masks using OpenCV and NumPy to extract
the following measurements:

- Tumour area in pixels
- Tumour percentage relative to the entire image
- Bounding-box width
- Bounding-box height
- Tumour perimeter in pixels

Physical measurements require reliable spatial
calibration or pixel-spacing information.

## System Architecture

    Input Brain MRI Image
             |
      Image Preprocessing
             |
       +-----+------+
       |            |
    MobileNet    MLU-Net
       |            |
    Tumour       Tumour
    Classification Mask
       |            |
    Grad-CAM     Quantitative
    Visualization Analysis
       |            |
       +-----+------+
             |
     Streamlit Application
             |
       Integrated Results

## Dataset

The project uses the BRISC dataset for brain tumour
classification and segmentation.

The classification task uses labelled brain MRI images,
while the segmentation task uses MRI images paired
with corresponding ground truth masks.

Dataset preparation includes image preprocessing,
resizing, normalization and appropriate dataset
partitioning for model development and evaluation.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| MobileNet | Brain tumour classification |
| MLU-Net | Brain tumour segmentation |
| Grad-CAM | Explainable AI |
| OpenCV | Image processing |
| NumPy | Numerical computations |
| Pandas | Data handling and analysis |
| Matplotlib | Result visualization |
| Scikit-learn | Performance evaluation |
| Google Colab | Module development and model training |
| Google Drive | Dataset and model storage |
| GitHub | Version control and documentation |
| Streamlit | Interactive user interface |
| VS Code | Application development and integration |

## Methodology

1. Dataset acquisition and exploration.
2. Image preprocessing and dataset preparation.
3. MobileNet-based classification model development.
4. MLU-Net-based segmentation model development.
5. Model training and performance evaluation.
6. Grad-CAM heatmap generation.
7. Quantitative measurement extraction.
8. Integration of the four modules.
9. Streamlit application development and testing.

## Performance Evaluation

### Classification Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Segmentation Metrics

- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU)

## Development Environment

Google Colab serves as the primary environment for
developing, training, evaluating and testing the
four project modules.

Google Drive provides storage for datasets, notebooks,
trained models, checkpoints and experimental results.

GitHub provides source code management, version control
and development documentation.

Visual Studio Code and Streamlit provide the environment
for integrating the developed modules into an
interactive application.

## Expected System Outputs

- Predicted brain tumour category
- Classification confidence score
- Predicted tumour segmentation mask
- Segmentation overlay on the MRI image
- Grad-CAM heatmap
- Grad-CAM overlay on the MRI image
- Quantitative tumour measurements

## Applications

- Academic research in medical image analysis
- Brain tumour MRI classification and segmentation
- Explainable artificial intelligence
- Quantitative medical image analysis
- Deep learning-based medical imaging research

## Reference Paper

B. P. Pradeep Kumar, Pramod K. B. Rangaiah,
and Robin Augustine.

"Efficient Deep Learning Architectures for Brain
Tumor Diagnosis: A Comparative Study of Xception,
MobileNet, MLUNet and DeepLabs."

Preprint available at:
https://ssrn.com/abstract=5334331

## Disclaimer

NeuroMap1 is intended for academic, educational and
research purposes only. It is not a clinically
validated diagnostic system and must not be used
as a substitute for professional medical diagnosis
or clinical decision-making.
