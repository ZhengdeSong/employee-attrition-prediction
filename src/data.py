"""Load the IBM HR data and build the model features."""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/hr_attrition.csv"
DATA_URL = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
DROP_COLS = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]  # constants and an ID
INTERACTIONS = [("OverTime_Yes", "JobSatisfaction"), ("MonthlyIncome", "JobLevel"),
                ("YearsAtCompany", "YearsSinceLastPromotion")]


def load_raw():
    """Read the dataset, downloading it on first use."""
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def clean(df):
    """Drop uninformative columns, encode the target as 1/0 and add log income."""
    df = df.drop(columns=DROP_COLS)
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    df["LogMonthlyIncome"] = np.log(df["MonthlyIncome"])
    return df


def add_products(X, pairs):
    """Add the product of each pair of columns. Returns (data, new column names)."""
    X, new = X.copy(), []
    for a, b in pairs:
        X[f"{a}_x_{b}"] = X[a] * X[b]
        new.append(f"{a}_x_{b}")
    return X, new


def make_features(df):
    """One-hot encode. Returns (X, y, numeric column names)."""
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols + ["Attrition"]]
    encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return encoded.drop(columns=["Attrition"]), encoded["Attrition"], num_cols


def split(X, y):
    """80/20 split that keeps the same attrition rate in both parts."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
