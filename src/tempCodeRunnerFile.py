# =========================================================
# TRAIN MODEL FOR SALES TIER PREDICTION
# =========================================================

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/train.csv")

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
# CREATE SALES TIER TARGET
# =========================================================

df["Sales_Tier"] = pd.qcut(
    df["Sales"],
    q=3,
    labels=["Low", "Medium", "High"]
)

# =========================================================
# LABEL ENCODING
# =========================================================

le_ship = LabelEncoder()
le_segment = LabelEncoder()
le_region = LabelEncoder()
le_category = LabelEncoder()
le_subcategory = LabelEncoder()

df["Ship_Mode_enc"] = le_ship.fit_transform(df["Ship Mode"])

df["Segment_enc"] = le_segment.fit_transform(df["Segment"])

df["Region_enc"] = le_region.fit_transform(df["Region"])

df["Category_enc"] = le_category.fit_transform(df["Category"])

df["Sub_Category_enc"] = le_subcategory.fit_transform(
    df["Sub-Category"]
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
# MODEL TRAINING
# =========================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================================
# EVALUATION
# =========================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Model Accuracy: {accuracy:.2f}")

# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(model, "model.pkl")

print("✅ model.pkl saved successfully")