# Hybrid CNN + Machine Learning for Animal Image Classification

A hybrid image classification project that combines Convolutional Neural Networks (CNN) with traditional Machine Learning algorithms to improve classification accuracy.

Instead of using the CNN only for prediction, this project extracts deep features from the trained CNN and uses them as input to Machine Learning classifiers such as Random Forest, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM).

---

## 📌 Project Overview

Deep learning models are excellent feature extractors. This project leverages that capability by:

1. Training a CNN on an image dataset.
2. Extracting deep feature vectors from the trained CNN.
3. Using those features to train Machine Learning classifiers.
4. Comparing CNN performance with the hybrid CNN + ML approach.

The project demonstrates that combining deep feature extraction with traditional machine learning can improve classification performance.

---

## ✨ Features

- CNN-based image classification
- Deep feature extraction using CNN
- Global Average Pooling (GAP) feature extraction
- Dense feature generation
- Random Forest classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Model comparison
- Confusion Matrix
- Accuracy and Loss visualization
- Performance comparison graphs

---

## 🛠 Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

---

## 📂 Project Structure

```
.
├── train_cnn.py
├── train_deeper_cnn.py
├── extract_features.py
├── train_ml_models.py
├── final_model_comparison.py
├── final_model_comparison_trials.py
├── dataset/
├── features/
├── models/
├── README.md
```

---

## 🔄 Workflow

```
Dataset
   │
   ▼
Train CNN
   │
   ▼
Extract CNN Features
   │
   ▼
Feature Vector Generation
   │
   ▼
Train ML Models
(KNN • Random Forest • SVM)
   │
   ▼
Performance Comparison
   │
   ▼
Best Hybrid Model
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/adarshbm07/<repository-name>.git
```

Move into the project directory

```bash
cd <repository-name>
```

Install dependencies

```bash
pip install tensorflow keras opencv-python numpy pandas matplotlib seaborn scikit-learn
```

---

## ▶️ Usage

### 1. Train the CNN

```bash
python train_cnn.py
```

or

```bash
python train_deeper_cnn.py
```

### 2. Extract CNN Features

```bash
python extract_features.py
```

### 3. Train Machine Learning Models

```bash
python train_ml_models.py
```

### 4. Compare Models

```bash
python final_model_comparison.py
```

---

## 📈 Results

### CNN Validation Accuracy

**96.74%**

### Machine Learning Accuracy

| Model | Accuracy |
|-------|---------:|
| Random Forest | **98.91%** |
| KNN | 97.83% |
| SVM | 96.74% |

The hybrid CNN + Random Forest model achieved the best overall performance among the evaluated classifiers.

---

## 📊 Output Visualizations

The project generates:

- CNN Training Accuracy
- CNN Validation Accuracy
- CNN Training Loss
- CNN Validation Loss
- Confusion Matrix
- ML Model Comparison
- CNN vs Hybrid Model Comparison

---

## 📌 Applications

- Animal Image Classification
- Wildlife Monitoring
- Computer Vision
- Image Recognition
- Deep Feature Learning
- Hybrid AI Systems

---

## 🔮 Future Improvements

- Transfer Learning (ResNet50, EfficientNet, MobileNet)
- Multi-class Classification
- Larger Dataset Support
- Model Deployment using Flask or Streamlit
- Hyperparameter Optimization
- Real-time Image Prediction

---

## 👨‍💻 Author

**Adarsha B M**

GitHub: https://github.com/adarshbm07

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
