# 💓 Myocardial Infarction (Heart Attack) Risk Prediction

A machine learning + deep learning project that predicts a patient's risk of myocardial infarction (heart attack) complications/mortality from clinical data, served through a simple Streamlit web app.

## Overview

The project trains and compares multiple models (Logistic Regression, Random Forest, XGBoost, and a Keras deep learning model) on the **Myocardial Infarction Complications** dataset to predict the `LET_IS` outcome (mortality/complication status). It goes through the full pipeline: missing-value handling, feature selection, class-imbalance correction (SMOTE / SMOTE-Tomek), hyperparameter tuning (GridSearchCV / RandomizedSearchCV), and model evaluation. The best-performing ML model and a separate DL model are both exposed in an interactive prediction app.

## Features

- Data preprocessing: median imputation, feature scaling (`StandardScaler`)
- Feature selection via Random Forest importance, `SelectKBest`, and RFE
- Class balancing with SMOTE / SMOTE-Tomek to handle the skewed outcome distribution
- Model training & tuning: Logistic Regression, Random Forest, XGBoost
- A deep learning model (`best_dl_model.h5`) with a TensorFlow Lite export (`best_dl_model.tflite`) for lightweight deployment
- A Streamlit app (`app.py`) that takes patient inputs and returns both an ML-based and a DL-based risk prediction side by side

## Input Features

The deployed app predicts risk from 8 clinical features:

| Feature | Description |
|---|---|
| `AGE` | Patient age |
| `S_AD_KBRIG` | Systolic blood pressure |
| `D_AD_KBRIG` | Diastolic blood pressure |
| `GB` | Diabetes (0/1) |
| `IBS_NASL` | Family history of heart disease (0/1) |
| `SIM_GIPERT` | Hypertension (0/1) |
| `INF_ANAM` | Number of previous heart attacks |
| `ZSN` | Chronic heart failure (0/1) |

## Project Structure

```
.
├── HeartAttackRisk.ipynb   # Main notebook: preprocessing, training, tuning, evaluation
├── Untitled.ipynb          # Notebook scratch work (app/scaler testing)
├── Untitled1.ipynb         # Notebook scratch work (feature selection, tuning experiments)
├── app.py                  # Streamlit app for live predictions
├── best_model.pkl          # Saved best-performing ML model
├── best_dl_model.h5         # Saved deep learning model
├── best_dl_model.tflite     # TensorFlow Lite export of the DL model
└── scaler.pkl               # Saved StandardScaler used for preprocessing inputs
```

## Getting Started

### Prerequisites

```bash
pip install streamlit numpy pandas scikit-learn xgboost tensorflow imbalanced-learn matplotlib seaborn
```

### Run the app

```bash
streamlit run app.py
```

This launches a local web page where you can enter a patient's details and get both an ML model prediction and a deep learning model prediction, each with a confidence score.

## Dataset

Trained on the **Myocardial Infarction Complications Database**, using `LET_IS` (mortality outcome) as the prediction target.

## Disclaimer

This project is for educational/research purposes only and is **not** a substitute for professional medical diagnosis or advice.
