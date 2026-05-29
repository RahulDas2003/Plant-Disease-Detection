# 🌿 Plant Disease Detection Using CNN

## 🚀 Overview

This project is a deep learning-based tool to identify whether a plant leaf is healthy or affected by a disease using images. It empowers farmers to detect diseases early by simply uploading a photo of a leaf.

## 🎯 Objective

- Train a Convolutional Neural Network (CNN) on leaf images.
- Classify images into "Healthy" or specific plant diseases.
- Provide a user-friendly prediction tool (via Streamlit).

## 📁 Folder Structure

plant_disease_detection/
├── data/ # Training and test datasets
├── src/ # Training, prediction, evaluation scripts
├── saved_model/ # Trained Keras model
├── streamlit_app.py # Frontend using Streamlit
├── requirements.txt # Python packages
└── README.md


## 🧠 Model

- CNN with Conv2D, MaxPooling2D, Dropout
- Optimizer: Adam
- Loss: Categorical Crossentropy
- Metrics: Accuracy

## 🖼️ Dataset

Dataset must be structured like:
data/train/
Healthy/
Disease_A/
Disease_B/
data/test/
Healthy/
Disease_A/
Disease_B/



Free dataset: [PlantVillage on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

## 📊 Results

- Accuracy: ~90% (depending on dataset & tuning)
- Evaluated using validation/test dataset

## 🌐 Streamlit Deployment

To launch:

```bash
streamlit run streamlit_app.py
📦 Installation

pip install -r requirements.txt

📌 Future Enhancements
Mobile deployment using TensorFlow Lite

Real-time webcam prediction

Localization of disease name and treatment info