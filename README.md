# CNN-BRAIN-TUMOR-DETETCTION
BRAIN TUMOR DETETCTION USING MRI IMAGES 

# 🧠 Brain Tumor MRI Classification with EfficientNetB0 + Grad-CAM

This project classifies brain MRI images into **four categories**:

- Glioma  
- Meningioma  
- No tumor  
- Pituitary  

It uses transfer learning with **EfficientNetB0**, followed by selective fine-tuning. The notebook also generates Grad-CAM heatmaps to visualize which image regions influenced each prediction, and includes an optional Gradio interface for uploading an MRI image. [1]

> ⚠️ **Disclaimer:** This is a research/educational demo, not a medical diagnostic tool. Do not use its predictions for clinical decisions.

## 📊 Results

| Metric | Value |
|---|---:|
| Test accuracy | **89.31%** |
| Test images | 1,600 |
| Correct predictions | 1,429 |
| Best validation accuracy | **94.46%** |
| Misclassified test images | 171 |

Per-class test performance:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.9527 | 0.7550 | 0.8424 | 400 |
| Meningioma | 0.8727 | 0.8225 | 0.8468 | 400 |
| No tumor | 0.9174 | 1.0000 | 0.9569 | 400 |
| Pituitary | 0.8468 | 0.9950 | 0.9149 | 400 |

The model performs especially well on `notumor` and `pituitary`, while glioma has lower recall, indicating that some glioma cases are misclassified as another category. [1]

## 🗂️ Dataset

The notebook expects a zip archive containing `Training` and `Testing` folders, with one subfolder per class.

```text
brain_tumor_dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

The original run used:

- 5,600 training images: 1,400 per class  
- 1,600 held-out test images: 400 per class  
- 20% of the training set reserved for validation, giving 4,480 training and 1,120 validation images. [1]

You can upload the dataset zip directly to Google Colab or place it in Google Drive; the notebook automatically searches for and extracts it. [1]

## ⚙️ Model Architecture

The classifier is built with TensorFlow/Keras and uses an ImageNet-pretrained EfficientNetB0 backbone. [1]

```text
Input image (224 × 224 × 3)
        ↓
Data augmentation
        ↓
EfficientNetB0 backbone
        ↓
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dropout (0.4)
        ↓
Dense(256, ReLU)
        ↓
Dropout (0.3)
        ↓
Dense(4, Softmax)
```

### Training strategy

1. **Stage 1 — Transfer learning:**  
   The EfficientNetB0 backbone is frozen, and only the new classification head is trained for up to 10 epochs using Adam with learning rate `1e-3`. [1]

2. **Stage 2 — Fine-tuning:**  
   The top 100 layers remain frozen, while later layers are unfrozen. BatchNormalization layers remain frozen for stability. Fine-tuning uses Adam with learning rate `1e-5` for up to 20 epochs. [1]

### Augmentation

Training images are augmented with:

- Horizontal flips  
- Small rotations  
- Translation  
- Zoom  
- Contrast changes  

The augmentation layers run inside the model and are active only during training. [1]

## 📈 Callbacks

The training pipeline uses:

- `ModelCheckpoint`: saves the best weights based on validation accuracy  
- `EarlyStopping`: stops training when validation accuracy stops improving  
- `ReduceLROnPlateau`: reduces the learning rate when validation loss plateaus  

The best Stage 1 weights are saved as `stage1.weights.h5`, and the final fine-tuned weights are saved as `best.weights.h5`. [1]

## 🔍 Grad-CAM Explainability

The notebook includes Grad-CAM visualizations for:

- Sample predictions from each class  
- Misclassified examples  
- Heatmaps showing the regions most influential to the prediction  
- Overlays combining the original MRI image and Grad-CAM heatmap  

Grad-CAM helps make the model’s decision more interpretable, though it does not prove clinical correctness. [1]

## 🖥️ Gradio Demo

The notebook optionally launches a Gradio app where you can upload a brain MRI slice. It returns:

- Predicted class  
- Class probabilities  
- Grad-CAM overlay image  

The app title is **“Brain Tumor MRI Classifier — EfficientNetB0 + Grad-CAM”** and explicitly labels itself as a research demo rather than a clinical-use system. [1]

## 📦 Outputs

After running the notebook, the `results/` directory contains:

```text
results/
├── best.weights.h5
├── brain_tumor_effnet_final.keras
├── confusion_matrix.png
├── training_curves.png
├── gradcam_samples.png
├── gradcam_errors.png
└── results.txt
```

The trained Keras model and all result files are also packaged into `brain_tumor_results.zip` for download. [1]

## 🧪 Requirements

The notebook was run with:

- Python  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  
- Seaborn  
- scikit-learn  
- Pillow  
- Gradio  

Install dependencies with:

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow gradio
```

A GPU is strongly recommended; the notebook asserts that a GPU is available before training. [1]

## 🚀 How to Run

1. Open `brain_tumor_final-1.ipynb` in Google Colab.  
2. Set the runtime to **GPU**.  
3. Upload your dataset zip or place it in Google Drive.  
4. Run the notebook cells in order.  
5. Review the test accuracy, confusion matrix, training curves, and Grad-CAM outputs.  
6. Optionally launch the Gradio interface for interactive MRI predictions. [1]

## 📁 Repository Structure

```text
.
├── brain_tumor_final-1.ipynb
├── README.md
├── requirements.txt
└── results/
    ├── best.weights.h5
    ├── brain_tumor_effnet_final.keras
    ├── confusion_matrix.png
    ├── training_curves.png
    ├── gradcam_samples.png
    ├── gradcam_errors.png
    └── results.txt
```

## 🏷️ Suggested GitHub Topics

```text
deep-learning
tensorflow
keras
efficientnet
transfer-learning
brain-tumor-classification
medical-imaging
grad-cam
explainable-ai
gradio
computer-vision
```
