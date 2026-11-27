# 🩺 Diabetes Prediction System

An AI/ML-powered web application that predicts whether a person may have diabetes based on patient health measurements using a Machine Learning classification model.

The application is built using Python and Streamlit, with a trained Decision Tree Classifier integrated into an interactive web interface.

## 🚀 Project Overview

This project demonstrates an end-to-end Machine Learning workflow, from data preprocessing and model training to deployment through a Streamlit application.

Users can enter patient information and receive a model prediction along with the positive-class probability.

## 🚀 Live Demo

https://diabetes-prediction-system-knyf3brtaacfsy3qsc2hyq.streamlit.app/

## ✨ Features

- Interactive and responsive Streamlit interface.
- Patient information input form.
- Machine Learning-based diabetes prediction.
- Data preprocessing using Scikit-learn Pipeline.
- Missing-value handling using median imputation.
- Feature scaling using StandardScaler.
- Prediction probability display.
- Dark-themed Black and Red UI.

## 🧠 Machine Learning Workflow

1. Dataset Loading
2. Data Exploration and Analysis
3. Data Cleaning and Handling Invalid Zero Values
4. Train-Test Split
5. Missing Value Imputation
6. Feature Scaling
7. Model Training using Decision Tree Classifier
8. Model Evaluation
9. Model Serialization using Joblib
10. Streamlit Application Development

## 📊 Dataset Information

The dataset contains 768 records and 9 columns.

**Input Features:**

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Skin fold thickness |
| Insulin | Insulin level |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Patient age |

**Target Variable:**
- `Outcome`: 0 = Non-diabetic, 1 = Diabetic.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Google Colab
- VS Code
- Git and GitHub

## 📁 Project Structure

```text
Diabetes_Prediction/
│
├── app.py
├── diabetes_model.pkl
├── diabetes.csv
├── Diabetes.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate into the project directory**

```bash
cd Diabetes_Prediction
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the virtual environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser.

## ⚠️ Disclaimer

This application is developed for educational and demonstration purposes only. Its predictions are based on a Machine Learning model and must not be considered a medical diagnosis or a substitute for professional healthcare advice.

## 👨‍💻 Author

Developed as an AI/ML learning project to explore data preprocessing, classification algorithms, model deployment, and interactive application development.
