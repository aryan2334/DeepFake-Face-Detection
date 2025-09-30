# DeepFake vs Real Human Face Detection (CNN)

This project focuses on detecting **DeepFake human face images** using a custom **Convolutional Neural Network (CNN)** built from scratch.  
With the rise of AI-generated media, it is becoming increasingly important to distinguish between **real** and **synthetically generated faces** for digital security and authenticity.

---

## 📌 Project Overview
- **Goal:** Classify whether a given human face is *real* or *DeepFake*.  
- **Approach:** Built and trained a CNN model from scratch (no transfer learning, no pre-trained models).  
- **Dataset:** 134,000+ images
  - **Real Faces:** 70,000 (from [FFHQ dataset])  
  - **Fake Faces:** 64,000 (from Flux1.dev, Flux1.pro, and SDXL generators)  
- **Performance:** Achieved **96.34% accuracy** and **0.987 AUC** on test data.

---

## ⚙️ Methodology
1. **Data Preprocessing**
   - Resized images to 128×128
   - Applied augmentation (rotation, zoom, flips, shifts)
   - Balanced real/fake classes

2. **CNN Architecture**
   - 3 Convolutional blocks (Conv → BatchNorm → MaxPooling → Dropout)
   - Dense layers with ReLU + Sigmoid output
   - ~8.7M trainable parameters  

3. **Training**
   - Optimizer: Adam (lr = 1e-4)  
   - Loss: Binary Crossentropy  
   - Batch size: 64  
   - EarlyStopping, ReduceLROnPlateau, ModelCheckpoint used  

---

## 🛠️ Technology Stack
- **Python 3.11**
- **TensorFlow / Keras**
- **NumPy, Pandas, OpenCV, Matplotlib**
- **Google Colab (T4 GPU)**

---

## 📊 Results
- **Training Accuracy:** 95.97%  
- **Validation Accuracy:** 95.63%  
- **Test Accuracy:** 96.34%  
- **Test AUC:** 0.9871  

✅ The model generalizes well, performing reliably even on unseen real-world images.  


