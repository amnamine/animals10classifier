# 🐾 Animals10 Classifier

A comprehensive deep learning project for classifying animal images into 10 distinct categories. This repository features a high-accuracy ResNet50 model and two interactive user interfaces: a modern web-based UI built with **Streamlit** and a native desktop application built with **Tkinter**.

## 📖 Project Overview

This project implements **Transfer Learning** using the **ResNet50** architecture to identify animals from photos. The model was trained on the [Animals-10 Kaggle Dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10), which contains images organized into folders with Italian names.

### 🦁 Supported Classes
The model recognizes the following 10 animals (mapped from their Italian folder names):
- 🐶 **Dog** (*cane*)
- 🐴 **Horse** (*cavallo*)
- 🐘 **Elephant** (*elefante*)
- 🦋 **Butterfly** (*farfalla*)
- 🐔 **Chicken** (*gallina*)
- 🐱 **Cat** (*gatto*)
- 🐄 **Cow** (*mucca*)
- 🐑 **Sheep** (*pecora*)
- 🕷️ **Spider** (*ragno*)
- 🐿️ **Squirrel** (*scoiattolo*)

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed. You will need the following libraries:
```bash
pip install tensorflow pillow numpy streamlit
```

### Model File
The applications expect a trained model file named `animal.keras` to be present in the root directory.

---

## 🎨 User Interfaces

The project provides two ways to interact with the model:

### 1. Web Interface (Streamlit)
A sleek, modern web application with a dark theme, real-time probability bars, and a responsive layout.
- **Run Command:**
  ```bash
  streamlit run streamlit_app.py
  ```
- **Features:**
  - Drag-and-drop image uploading.
  - Top-5 prediction visualization with progress bars.
  - Detailed index mapping display.
  - Fully responsive design.

### 2. Desktop Interface (Tkinter)
A high-performance native desktop application with a custom dark-themed UI and smooth animations.
- **Run Command:**
  ```bash
  python tkinter_app.py
  ```
- **Features:**
  - Fullscreen support (Press `Esc` to exit).
  - Asynchronous model loading (UI remains responsive).
  - Detailed hero card for the top prediction.
  - Scrollable results panel for top-5 probabilities.

---

## 🧠 Model Architecture & Training

The training logic is documented in [animals10.ipynb](file:///d%3A/AMINE2/COURS%20FAC/LEARNING/Python/WORK/ANIMALSDATA/code/animals10.ipynb).

- **Base Model:** ResNet50 (pre-trained on ImageNet).
- **Technique:** Transfer Learning (Fine-tuning top layers).
- **Input Size:** 224x224 pixels.
- **Optimization:** Adam optimizer with `preprocess_input` specifically for ResNet50.
- **Output:** Softmax layer with 10 units representing the animal classes.

### Folder-to-Index Mapping
The dataset folders are sorted alphabetically in Italian, which dictates the model's output indices:
1. `cane` → 0
2. `cavallo` → 1
3. `elefante` → 2
4. `farfalla` → 3
5. `gallina` → 4
6. `gatto` → 5
7. `mucca` → 6
8. `pecora` → 7
9. `ragno` → 8
10. `scoiattolo` → 9

---

## 📂 Repository Structure

- [animals10.ipynb](file:///d%3A/AMINE2/COURS%20FAC/LEARNING/Python/WORK/ANIMALSDATA/code/animals10.ipynb): Jupyter notebook containing data preprocessing, model training, and evaluation logic.
- [streamlit_app.py](file:///d%3A/AMINE2/COURS%20FAC/LEARNING/Python/WORK/ANIMALSDATA/code/streamlit_app.py): Source code for the Streamlit-based web application.
- [tkinter_app.py](file:///d%3A/AMINE2/COURS%20FAC/LEARNING/Python/WORK/ANIMALSDATA/code/tkinter_app.py): Source code for the Tkinter-based desktop application.
- `animal.keras`: The saved trained model (required for running the apps).

---

## 📜 Credits
- **Dataset:** [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) by Alessio Corrado.
- **Model Architecture:** [ResNet50](https://arxiv.org/abs/1512.03385) by Microsoft Research.

---
*Created as part of a Python Deep Learning learning project.*
