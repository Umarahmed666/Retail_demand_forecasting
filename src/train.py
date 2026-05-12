# =========================================================
# IMPORTS
# =========================================================

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================================================
# LOAD DATA
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "train.csv"
)

df = pd.read_csv(csv_path)

# =========================================================
# DATE FEATURES
# =========================================================

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    dayfirst=True,
    errors="coerce"
)

df["Month"] = df["Order Date"].dt.month

df["Day"] = df["Order Date"].dt.day

# =========================================================
# CREATE SALES TIER
# =========================================================

low = df["Sales"].quantile(0.33)

medium = df["Sales"].quantile(0.66)

def sales_tier(x):

    if x <= low:
        return "Low"

    elif x <= medium:
        return "Medium"

    else:
        return "High"

df["Sales_Tier"] = df["Sales"].apply(sales_tier)

# =========================================================
# ENCODE COLUMNS
# =========================================================

df["Ship_Mode_enc"] = (
    df["Ship Mode"]
    .astype("category")
    .cat.codes
)

df["Segment_enc"] = (
    df["Segment"]
    .astype("category")
    .cat.codes
)

df["Region_enc"] = (
    df["Region"]
    .astype("category")
    .cat.codes
)

df["Category_enc"] = (
    df["Category"]
    .astype("category")
    .cat.codes
)

df["Sub_Category_enc"] = (
    df["Sub-Category"]
    .astype("category")
    .cat.codes
)

# =========================================================
# FEATURES
# =========================================================

X = df[[

    "Ship_Mode_enc",
    "Segment_enc",
    "Region_enc",
    "Category_enc",
    "Sub_Category_enc",
    "Month",
    "Day"

]]

y = df["Sales_Tier"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MODEL
# =========================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================================
# ACCURACY
# =========================================================

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print(f"Accuracy: {acc:.2f}")

# =========================================================
# SAVE MODEL
# =========================================================

model_path = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "model.pkl"
)

joblib.dump(model, model_path)

print("✅ model.pkl saved successfully")
