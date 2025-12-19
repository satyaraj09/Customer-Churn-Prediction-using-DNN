# Customer Churn Prediction using Deep Neural Networks with Embeddings

## 📌 Project Overview

Customer churn prediction is a critical business problem in the telecom industry.  
This project builds a **Deep Neural Network (DNN)** using **categorical embeddings** to predict whether a customer is likely to churn.

Instead of traditional one-hot encoding, the model learns dense representations for categorical features, improving generalization and scalability for tabular data.

Dataset used: **Telco Customer Churn (Kaggle)**

---

## 🎯 Business Objective

- Identify customers likely to churn
- Maximize **recall** to reduce missed churners
- Enable data-driven customer retention strategies

---

## 🧠 Key Concepts Applied

- Categorical embeddings for tabular deep learning
- Feature engineering for mixed data types
- Dropout & L2 regularization
- ROC-AUC–based evaluation
- Business cost–based threshold optimization
- Production-style multi-input neural network

---

## 🗂 Dataset Description

**Rows:** 7,043  
**Target:** `Churn` (Yes / No)

### Feature Types:

- **Categorical:** Contract, InternetService, PaymentMethod, etc.
- **Numerical:** Tenure, MonthlyCharges, TotalCharges

---

## ⚙️ Data Preprocessing

- Converted `TotalCharges` to numeric and handled missing values
- Label-encoded categorical features (for embeddings)
- Standardized numerical features
- Stratified train-test split

---

## 🏗 Model Architecture

- Separate embedding layers for each categorical feature
- Dense layers with ReLU activation
- Dropout & L2 regularization
- Sigmoid output for binary classification

Inputs:

- 15 categorical embedding inputs
- 1 numerical feature input

Dense Layers:

- 128 → 64 → 32
  Output:
- Binary churn probability

---

## 📊 Model Performance

| Metric                    | Value    |
| ------------------------- | -------- |
| ROC-AUC                   | **0.83** |
| Accuracy                  | 0.79     |
| Precision (0.5 threshold) | 0.66     |
| Recall (0.5 threshold)    | 0.43     |
| Recall (0.3 threshold)    | **0.78** |
| Precision (0.3 threshold) | 0.52     |

✔ Threshold tuning significantly improved churn detection rate.

---

## 📈 Business Insight

- Default classification thresholds are **not optimal for churn**
- Lowering the threshold captures more at-risk customers
- Acceptable precision trade-off for high-value retention actions

---

## 🛠 Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib, Seaborn

---

## 🚀 How to Run

1. Clone the repository
2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Run the notebook or Python script

---

## 🔮 Future Improvements

- Class-weighted loss optimization
- Probability calibration
- SHAP-based interpretability
- Comparison with XGBoost / CatBoost
- Model deployment via FastAPI

---

## ⭐ If you like this project

Give it a star ⭐ and feel free to fork or contribute!

```

```
