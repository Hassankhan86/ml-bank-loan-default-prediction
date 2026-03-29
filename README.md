# 📊 Bank Load Default Prediction – Machine Learning Classification Project

## 📌 Project Overview

### This project builds a Machine Learning classification model to predict whether a customer will default on a loan.

### The goal is to:
- Analyze customer financial behavior
- Perform data cleaning & EDA
- Engineer meaningful features
- Train classification models
- Evaluate performance
- Deploy a prediction-ready pipeline

---

## ⚡ Installation & Setup

Follow these steps to run the project locally:

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Hassankhan86/ml-bank-loan-default-prediction.git
cd your-repo
```

### 2️⃣ Create virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate   # For Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit app

```bash
streamlit run app.py or python -m streamlit run app\main.py
```
## Web App Screenshot
![web-ss-1.png](web-ss-1.png)
### After Prediction
![alt text](web-ss-2.png)
---
## 📂 Dataset Description
The dataset is a merged dataset of three sources using customer_id:

- Customers data – demographic and personal info
- Loans data – loan amount, purpose, and duration
- Bureau data – credit accounts, enquiries, payment history

---

## 🧾 Feature Description

| Feature                       | Description                                                                    |
| ----------------------------- | ------------------------------------------------------------------------------ |
| Number of Open Accounts       | Current active credit accounts                                                 |
| Number of Closed Accounts     | Previously opened but now closed accounts                                      |
| Enquiry Count                 | Number of times lenders checked credit report                                  |
| Credit Utilization Ratio      | Percentage of credit limit being used (Used Credit / Total Credit Limit × 100) |
| Delinquent Months             | Total months missed payments                                                   |
| DPD (Days Past Due)           | Days late on payment                                                           |
| Months Since Last Delinquency | Time since last missed payment                                                 |
| Loan Amount                   | Total loan borrowed                                                            |
| Loan Purpose                  | Reason for taking the loan                                                     |
| Loan to Income Ratio (DTI)    | % of income allocated to debt repayment                                        |
| Total Loan Months             | Total loan duration in months                                                  |


---

## ⚙️ Data Preprocessing
### Train-Test Split
- Separated features (X) and target (y)
- Applied train_test_split()
- Prevented data leakage

## 🧹 Data Cleaning
- Checked dataset shape
- Fixed missing values in residence_type column using mode
- Removed duplicate records
- Separated numerical and categorical columns
- Detected outliers using boxplots
- Checked distributions using histograms
- Removed outliers in processing_fee
- Cleaned inconsistent categorical values

---

## 🔎 Exploratory Data Analysis (EDA)
The goal of EDA was to understand feature behavior and identify relationships with the target variable (default).

### Steps Performed:
- Analyzed each numerical feature
- Visualized distributions using Histograms and Boxplots (for outlier detection)
- Used KDE plots to compare: Feature Distribution vs Target (Default = 0 / 1)
### This helped to:
- Identify features with strong separation power
- Detect skewed distributions
- Understand customer risk patterns
- Observe behavior differences between defaulters and non-defaulters

---

## 🏗 Feature Engineering
- Dropped Unnecessary Columns
- Scaling Numerical Features: Applied MinMaxScaler on numerical columns
-  Multicollinearity Check using VIF (Variance Inflation Factor)
- Removed features with high correlation
- Dropped columns with high VIF values (above threshold, e.g., VIF > 5 or 10)
- Categorical Feature Selection using WOE & IV: Used Weight of Evidence (WOE) and Information Value (IV) to evaluate predictive power of categorical variables.
- Categorical Feature Encoding: Applied One-Hot Encoding using: pandas.get_dummies()

---

## 🤖 Model Building

In this project, the main focus during model training was recall.
- Recall ensures that we minimize missed default customers, which is critical for credit risk prediction.

🔹 1. Models Trained on Imbalanced Dataset
| Model                    | Technique          | Precision | Recall | Accuracy |
| ------------------------ | ------------------ | --------- | ------ | -------- |
| Logistic Regression      | Default parameters | 0.85      | 0.72   | 0.96     |
| Random Forest Classifier | Default parameters | 0.86      | 0.70   | 0.96     |
| XGBClassifier            | Default parameters | 0.82      | 0.76   | 0.97     |


🔹 2. Models with Hyperparameter Tuning (RandomizedSearchCV)
| Model               | Technique          | Precision | Recall | Accuracy |
| ------------------- | ------------------ | --------- | ------ | -------- |
| Logistic Regression | RandomizedSearchCV | 0.83      | 0.74   | 0.96     |
| XGBClassifier       | RandomizedSearchCV | 0.77      | 0.84   | 0.96     |


🔹 3. Models with Class Imbalance Handling – Random Under Sampling
| Model               | Technique          | Precision | Recall | Accuracy |
| ------------------- | ------------------ | --------- | ------ | -------- |
| Logistic Regression | Default parameters | 0.51      | 0.96   | 0.92     |
| XGBClassifier       | Default parameters | 0.51      | 0.98   | 0.92     |


🔹 4. Models with Class Imbalance Handling – SMOTETomek
| Model               | Technique          | Precision | Recall | Accuracy |
| ------------------- | ------------------ | --------- | ------ | -------- |
| Logistic Regression | Default parameters | 0.55      | 0.94   | 0.93     |
| Logistic Regression | optuna             | 0.56      | 0.94   | 0.93     |
| XGBClassifier       | optuna             | 0.74      | 0.85   | 0.96     |

---

## Model Evaluation & Saving
🔹 Selected Model: Logistic Regression (Optuna) using SMOTETomek
- Training Method: Handled class imbalance with SMOTETomek
- Focus Metric: High recall to minimize missed default customers
- Performance: All key metrics — ROC-AUC, KS Statistic, and Gini Coefficient — indicate strong predictive performance for credit risk prediction

🔹 Model Saving
- The final trained model can be saved using Joblib: joblib.dump(model, "artifacts/model_data.joblib')
- Saved in modeldata/ folder for deployment or future predictions.
- Can be loaded later using: joblib.load("artifacts/model_data.joblib")

---

🚀 Build & Deployment – Streamlit App
- Built a Streamlit web application to interactively predict credit risk.
- Users can input customer details and receive real-time predictions.
- App can be run locally with:
    - pip install -r requirements.txt
    - streamlit run app.py

---