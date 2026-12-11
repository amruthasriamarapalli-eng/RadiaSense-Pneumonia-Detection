# 🩺 RadiaSense – Chest X-Ray Pneumonia Detection

An AI-powered Chest X-Ray Pneumonia Detection System using Deep Learning, MobileNetV2, Transfer Learning, and Grad-CAM Explainability.

## 📌 Project Overview

RadiaSense is an AI-based computer vision project designed to classify chest X-ray images into two categories:

- NORMAL
- PNEUMONIA

The project uses a pre-trained MobileNetV2 model with transfer learning and fine-tuning to identify image patterns associated with the two classes.

It also integrates Grad-CAM visualization to highlight image regions that contribute to the model's prediction and a Gradio dashboard for interactive image analysis.

## 🎯 Objectives

- Develop an image classification model for chest X-ray images.
- Apply transfer learning using MobileNetV2.
- Improve model performance through fine-tuning.
- Evaluate the model using classification metrics.
- Visualize model attention using Grad-CAM.
- Build an interactive web dashboard using Gradio.

## ✨ Key Features

- Chest X-ray image upload.
- NORMAL and PNEUMONIA classification.
- Class probability display.
- Configurable decision threshold.
- Grad-CAM heatmap generation.
- Original X-ray and highlighted image comparison.
- Interactive Gradio dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning |
| MobileNetV2 | Transfer learning model |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| Gradio | Web dashboard |
| Google Colab | Development environment |

## 📂 Dataset

**Dataset:** Chest X-Ray Images (Pneumonia)

**Source:** Kaggle

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains two image categories:

- NORMAL
- PNEUMONIA

Dataset distribution used in this project:

| Dataset | NORMAL | PNEUMONIA |
|---|---:|---:|
| Training and validation source | 1,341 | 3,875 |
| Independent test set | 234 | 390 |

The training dataset was divided into training and validation sets using stratified splitting to preserve class proportions.

## ⚙️ Methodology

### 1. Data Loading and Exploration
Loaded chest X-ray images from the Kaggle dataset and examined class distributions.

### 2. Image Preprocessing
- Resized images to 224 × 224 pixels.
- Converted images into three-channel format.
- Prepared TensorFlow datasets.
- Applied image augmentation.

### 3. Model Development
Used MobileNetV2 with ImageNet pre-trained weights and transfer learning.

A Global Average Pooling layer, Dropout layer, and Softmax output layer were added for classification.

### 4. Model Training
Trained the classification head using class weights and validation monitoring.

### 5. Fine-Tuning
Unfroze selected MobileNetV2 layers and fine-tuned the model using a lower learning rate.

### 6. Threshold Selection
Selected a decision threshold of 0.38 using validation data based on balanced accuracy.

### 7. Model Evaluation
Evaluated the final model on an independent test dataset.

### 8. Explainable AI
Implemented Grad-CAM to generate heatmaps and overlay visualizations.

### 9. Dashboard Development
Created an interactive Gradio application for image upload, prediction, probability display, and visualization.

## 🧠 Model Architecture

**MobileNetV2 + Transfer Learning**

The architecture consists of:

1. Input Layer – 224 × 224 × 3
2. Data Augmentation
3. MobileNetV2 Feature Extractor
4. Global Average Pooling
5. Dropout
6. Dense Softmax Classification Layer

Output classes:
- NORMAL
- PNEUMONIA

## 📊 Model Performance

### Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 97.13% |
| Best Decision Threshold | 0.38 |
| Balanced Accuracy at selected threshold | 98.09% |

### Independent Test Results

| Metric | Result |
|---|---:|
| Accuracy | 85.10% |
| Balanced Accuracy | 80.30% |
| NORMAL Recall | 61% |
| PNEUMONIA Recall | 99% |

### Test Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 143 | 91 |
| PNEUMONIA | 2 | 388 |

**Observation:** The model identifies most pneumonia images in the test set, but it also produces false-positive predictions for some NORMAL images. The difference between validation and test performance indicates a generalization limitation.

## 🔍 Grad-CAM Explainability

Grad-CAM is used to visualize image regions that contribute to the model's prediction.

The dashboard displays:

- Original X-ray image
- Grad-CAM heatmap
- Highlighted X-ray image

These visualizations represent model activations and should not be interpreted as medical evidence.

## 🖥️ Gradio Dashboard

The interactive dashboard allows users to:

1. Upload a chest X-ray image.
2. Click the Analyze X-Ray button.
3. View the predicted class.
4. View NORMAL and PNEUMONIA probabilities.
5. View Grad-CAM visualizations.

## 🚀 Running the Project

### Google Colab

1. Open the project notebook in Google Colab.
2. Install the required libraries:

```bash
!pip install -q tensorflow gradio opencv-python-headless scikit-learn matplotlib pillow kagglehub
```

3. Download or connect the Kaggle dataset.
4. Execute the notebook cells in order.
5. Train and evaluate the model.
6. Save the trained model.
7. Launch the Gradio dashboard.

### Loading the Saved Model

```python
import tensorflow as tf

model = tf.keras.models.load_model(
    "RadiaSense_FineTuned.keras"
)
```

The decision threshold and image size are stored separately in the configuration JSON file.

## 📁 Project Structure

```text
RadiaSense-Pneumonia-Detection/
│
├── README.md
│
├── notebooks/
│   └── Project3.ipynb
│
├── models/
│   ├── RadiaSense_FineTuned.keras
│   └── RadiaSense_config.json
│
├── screenshots/
│   ├── 01_Dashboard_Home.png
│   ├── 02_Normal_Prediction.png
│   ├── 03_Pneumonia_Prediction.png
│   └── 04_GradCAM_Visualization.png
│
└── requirements.txt
```

*This is the suggested repository structure. Add the folders and files as you organize your project.*

## 🔮 Future Improvements

- Improve generalization on independent test images.
- Reduce false-positive predictions.
- Evaluate on additional independent datasets.
- Explore more advanced image classification architectures.
- Improve model explainability.
- Deploy the dashboard on a permanent hosting platform.

## ⚠️ Medical Disclaimer

RadiaSense is developed strictly for educational and research purposes.

It is not a clinically validated medical diagnostic system and must not be used to diagnose pneumonia or make treatment decisions.

Always consult qualified healthcare professionals for medical diagnosis and treatment.

## 👩‍💻 Project Information

**Project Name:** RadiaSense  
**Domain:** Artificial Intelligence and Computer Vision  
**Model:** MobileNetV2  
**Interface:** Gradio  
**Explainability:** Grad-CAM  
**Development Platform:** Google Colab

---

⭐ If you find this project interesting, consider starring the repository!
