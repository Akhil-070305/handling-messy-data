# Data Preprocessing Assignment

## Overview
This project demonstrates essential data preprocessing steps required before training any machine learning model. It covers handling missing values, encoding categorical features, and scaling numerical features using a synthetic customer dataset.

---

## Files
| File | Description |
|------|-------------|
| `data_preprocessing.ipynb` | Jupyter Notebook with all three tasks implemented and explained |
| `README.md` | This file |

---

## Dataset
A synthetic customer DataFrame with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | int | Unique customer identifier |
| `age` | float | Customer age (contains missing values) |
| `city` | string | Customer city (contains missing values) |
| `gender` | string | Customer gender |
| `annual_income` | int | Annual income in INR |

---

## Tasks

### Task 1 — Clean the Data
- **Missing value imputation:** `age` is filled with the **median**; `city` is filled with the **mode**
- **Duplicate removal:** Duplicate rows are identified and dropped using `drop_duplicates()`

### Task 2 — Encode Categorical Columns
- **One-Hot Encoding** applied to `city` using `pd.get_dummies()` — creates binary columns for each city category
- **Label Encoding** applied to `gender` using `sklearn.preprocessing.LabelEncoder` — maps categories to integers

### Task 3 — Scale Numerical Features
- **Min-Max Scaling** (`MinMaxScaler`): Rescales `age` and `annual_income` to the range [0, 1]
- **Standardisation** (`StandardScaler`): Transforms features to have zero mean and unit variance

#### When to use which?
- Use **Min-Max Scaling** when features need to be in a bounded range (e.g., for neural networks, KNN) or when data is not normally distributed.
- Use **Standardisation** when data is approximately normally distributed or when using algorithms sensitive to feature magnitude (e.g., PCA, logistic regression, linear SVM). It is also more robust to outliers.

---

## Requirements
```
pandas
numpy
scikit-learn
```

Install with:
```bash
pip install pandas numpy scikit-learn
```

---

## How to Run
1. Open `data_preprocessing.ipynb` in Jupyter Notebook or JupyterLab
2. Run all cells in order (`Kernel > Restart & Run All`)
