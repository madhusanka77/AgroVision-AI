# 🌿 AgroVision AI

### Intelligent Plant Disease Detection & Explainable Crop Health Analysis

## Live Application

[![Live Demo](https://img.shields.io/badge/Live%20Demo-AgroVision%20AI-16A34A?style=for-the-badge&logo=streamlit)](https://agrovision-ai-7.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit&logoColor=white)
![EfficientNetB0](https://img.shields.io/badge/Model-EfficientNetB0-15803D)
![Test Accuracy](https://img.shields.io/badge/Test_Accuracy-91.80%25-16A34A)
![Explainable AI](https://img.shields.io/badge/XAI-Grad--CAM-0D9488)

AgroVision AI is a deep learning-powered computer vision application designed to identify selected plant leaf diseases and provide interpretable crop-health insights. It combines transfer learning, fine-tuned convolutional neural networks, Grad-CAM visual explanations, interactive model analytics, disease management guidance and downloadable PDF reports in a Streamlit interface.

The project compares **MobileNetV2** and **EfficientNetB0** using the same dataset splits. EfficientNetB0 was selected using validation loss and achieved **91.80% accuracy** on a held-out test set.

## Key Features

- **Plant disease classification:** Upload a leaf image or explore built-in sample images.
- **Prediction analysis:** View confidence scores and probabilities across all 10 supported classes.
- **Explainable AI:** Generate Grad-CAM heatmaps and overlays to visualize regions contributing to a prediction.
- **Model analytics:** Compare model performance, training curves and confusion matrices.
- **Disease library:** Explore symptoms, general treatment and prevention guidance for supported crop-health classes.
- **PDF reporting:** Download analysis reports with prediction results and visual explanations when generated.
- **Interactive interface:** Dark green dashboard, crop filtering and session-based analysis state.

## Supported Crops & Classes

| Crop | Supported classes |
| --- | --- |
| Tomato | Healthy, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot |
| Potato | Healthy, Early Blight, Late Blight |
| Bell Pepper | Healthy, Bacterial Spot |

**Total:** 3 crop types, 7 disease classes and 3 healthy classes.

## Dataset

A curated subset of the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) was used for training and evaluation.

| Split | Images |
| --- | ---: |
| Training | 3,246 |
| Validation | 699 |
| Testing | 707 |
| **Total** | **4,652** |

Nine classes contain 500 images each; the Potato Healthy class contains 152 images. Class weighting was used to address this imbalance. The dataset preparation workflow also checked for cross-split exact duplicate files and overlapping identified leaf groups, with zero overlaps detected by those checks.

## AI Architecture & Workflow

```mermaid
flowchart TD
    A[PlantVillage dataset] --> B[Dataset selection and grouped splitting]
    B --> C[Image preprocessing and augmentation]
    C --> D[MobileNetV2]
    C --> E[EfficientNetB0]
    D --> F[Transfer learning and fine-tuning]
    E --> G[Transfer learning and fine-tuning]
    F --> H[Validation-based model selection]
    G --> H
    H --> I[Selected EfficientNetB0 model]
    I --> J[Held-out test evaluation]
    I --> K[Streamlit application]
    K --> L[Disease prediction and probabilities]
    K --> M[Grad-CAM explanations]
    K --> N[Management guidance and PDF reports]
```

### Training Configuration

| Parameter | Configuration |
| --- | --- |
| Architectures | MobileNetV2, EfficientNetB0 |
| Pretrained weights | ImageNet |
| Image input | 224 × 224 RGB |
| Batch size | 32 |
| Optimizer | Adam |
| Loss function | Categorical cross-entropy |
| Transfer learning | Up to 10 epochs; frozen pretrained base |
| Fine-tuning | Up to 5 epochs; selected final base layers unfrozen |
| Learning rates | 0.001 initially; 0.00001 for fine-tuning |
| Regularization | Dropout, augmentation, early stopping |
| Class imbalance | Balanced class weights |
| Checkpoint selection | Minimum validation loss |
| Training environment | Google Colab GPU |

## Model Performance

### Held-out Test Results

All metrics below were measured on the same 707-image test split. Precision, recall and F1-score are macro-averaged.

| Metric | MobileNetV2 | EfficientNetB0 |
| --- | ---: | ---: |
| Accuracy | 90.38% | **91.80%** |
| Macro precision | 90.28% | **92.26%** |
| Macro recall | 90.93% | **92.27%** |
| Macro F1-score | 90.18% | **91.89%** |
| Test loss | 0.3166 | **0.2769** |

EfficientNetB0 was selected **before test evaluation** based on its lower validation loss (0.3395 versus 0.3491). It correctly classified 649 of 707 test images.

![Model comparison](assets/model_comparison.png)

### Training & Fine-Tuning

| Model | Transfer learning validation accuracy | Fine-tuned validation accuracy |
| --- | ---: | ---: |
| MobileNetV2 | 84.41% | 87.27% |
| EfficientNetB0 | 87.27% | 88.84% |

<details>
<summary>MobileNetV2 training curves</summary>

![MobileNetV2 training](assets/mobilenetv2_complete_performance.png)

</details>

<details>
<summary>EfficientNetB0 training curves</summary>

![EfficientNetB0 training](assets/efficientnetb0_complete_performance.png)

</details>

### Confusion Matrices

![Confusion matrix comparison](assets/confusion_matrix_comparison.png)

## Explainable AI — Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights spatial feature regions that positively contribute to a selected prediction. The application displays the original leaf, activation heatmap and blended overlay.

![Grad-CAM example](explainability/gradcam_improved.png)

Grad-CAM can also help investigate incorrect predictions. It is not a disease segmentation mask, severity measurement or confirmation of disease location.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Programming | Python |
| Deep learning | TensorFlow, Keras, MobileNetV2, EfficientNetB0 |
| Computer vision | Pillow, NumPy, image augmentation |
| Explainable AI | Grad-CAM |
| Data analysis & evaluation | pandas, scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web application | Streamlit, HTML, CSS |
| Reporting | ReportLab |
| Development | Google Colab, VS Code, Git, GitHub |

## Project Structure

```text
AgroVision-AI/
├── .streamlit/
│   └── config.toml
├── assets/                 # Training and evaluation graphs
├── explainability/         # Grad-CAM visualizations and results
├── models/
│   ├── agrovision_final.keras
│   ├── class_names.json
│   └── model_metadata.json
├── reports/                # Evaluation reports and dataset manifest
├── sample_images/          # Sample leaf images
├── utils/
│   ├── __init__.py
│   ├── prediction.py
│   └── gradcam.py
├── app.py                  # Streamlit application
├── test_model.py           # Local inference smoke test
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

Python 3.13 was used for local application testing with TensorFlow 2.21.0.

### 1. Clone the repository

```bash
git clone https://github.com/madhusanka77/AgroVision-AI.git
cd AgroVision-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Verify model inference

```bash
python -u test_model.py
```

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. The trained model is included, so retraining is not required to run inference.

## Application Usage

1. Open **Disease Detection** and upload a leaf photograph or choose a sample image.
2. Select **Analyze Leaf** to view predicted class and confidence scores.
3. Explore disease information and general management recommendations.
4. Open **Explainable AI** and generate the Grad-CAM visualization.
5. Download the PDF analysis report, or explore model analytics and the disease library.

## Limitations & Future Improvements

- The model is limited to the 10 supported crop-health classes and may assign unsupported images to one of them.
- The reported performance is from a held-out PlantVillage test split, not an independent real-world field evaluation.
- Tomato Early Blight achieved 66.67% recall, indicating an important area for improvement.
- Confidence scores are not calibrated diagnostic probabilities. Grad-CAM is an explanation technique, not a clinical or agronomic diagnosis.
- Future improvements include independent field-image evaluation, unknown-class detection, confidence calibration, additional crops and diseases, and improved mobile accessibility.

## Acknowledgements & Responsible Use

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) — source of leaf images.
- [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419) — Mohanty, Hughes and Salathé (2016).
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- [University of Minnesota Extension](https://extension.umn.edu/) — general plant disease management reference.

AgroVision AI is an educational decision-support prototype. Its predictions and management guidance should not replace professional agricultural advice. Third-party datasets, pretrained weights and dependencies remain subject to their respective terms.

## Author

Developed by **S. Pathum Madhusanka** — [GitHub](https://github.com/madhusanka77)

---

**AgroVision AI | Deep Learning · Computer Vision · Explainable AI**
