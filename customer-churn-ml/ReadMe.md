# Customer Churn Prediction using Machine Learning

Predict telecom customer churn using Machine Learning with data preprocessing, feature engineering, model comparison, and real-time prediction.

---

## 📌 Project Overview

This project builds an end-to-end Machine Learning pipeline to predict whether a telecom customer is likely to leave (churn) or stay with the company.

The system includes:

* Data cleaning and preprocessing
* Feature transformation using ColumnTransformer
* Model training and evaluation
* Model serialization using Pickle
* Real-time customer churn prediction interface

---

## 🏗️ Project Structure

```text
customer-churn-ml/
│
├── customer_churn_data.csv
├── requirements.txt
├── preprocess.py
└── main.py
```

---

## ⚙️ Workflow

```text
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
(Logistic Regression,
 Random Forest,
 Gradient Boosting)
      │
      ▼
Model Evaluation
      │
      ▼
Save Best Model (.pkl)
      │
      ▼
Real-Time Prediction
```

---

## 🔧 Data Preprocessing

The preprocessing module performs:

* Removal of unnecessary columns (`customerID`)
* Handling missing values
* Converting target labels:

  * Yes → 1
  * No → 0
* Numerical feature scaling
* Categorical feature encoding using One-Hot Encoding

### Numerical Features

```python
[
    'SeniorCitizen',
    'tenure',
    'MonthlyCharges',
    'TotalCharges'
]
```

### Categorical Features

```python
[
    'gender',
    'Partner',
    'Dependents',
    'PhoneService',
    'MultipleLines',
    'InternetService',
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies',
    'Contract',
    'PaperlessBilling',
    'PaymentMethod'
]
```

---

## 🤖 Machine Learning Models

The following models are trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

Evaluation Metrics:

* Accuracy
* ROC-AUC Score

---

## 💾 Model Serialization

The trained production model is saved as:

```text
churn_model_pipeline.pkl
```

This file contains:

* Data preprocessing pipeline
* Trained classifier

allowing direct predictions without retraining.

---


Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python main.py
```

The application will:

1. Load and preprocess data
2. Train and evaluate models
3. Save the trained model
4. Launch the prediction terminal

---

## 📊 Sample Results

```text
Logistic Regression  -> Accuracy: 50.09% | ROC-AUC: 0.4748
Random Forest        -> Accuracy: 48.89% | ROC-AUC: 0.4963
Gradient Boosting    -> Accuracy: 48.04% | ROC-AUC: 0.4632
```

---

## 🖥️ Sample Prediction

```text
Customer Churn Risk Analysis

Prediction: Stay

Risk Score: 43.47%

Recommendation:
Standard account maintenance.
```

---

## 📈 Technologies Used

* Python
* Pandas
* Scikit-Learn
* NumPy
* Pickle

---

## 🎯 Learning Outcomes

Through this project, you will learn:

* Data preprocessing techniques
* Feature engineering
* Classification algorithms
* Model evaluation
* Pipeline creation
* Model deployment using Pickle
* Real-time prediction systems

---

## 📄 License

This project is developed for educational and learning purposes.

---

### ⭐ Future Enhancements

* Web interface using Flask/Django
* Streamlit dashboard
* Hyperparameter tuning
* Advanced feature engineering
* Cloud deployment (AWS/Azure)
* Explainable AI using SHAP
![alt text](image.png)

