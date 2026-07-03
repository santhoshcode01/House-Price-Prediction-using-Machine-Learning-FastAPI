# ==========================================
# House Price Prediction Training Script
# Dataset: Kaggle House Prices
# ==========================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/train.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ==========================================
# Drop ID Column
# ==========================================

if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# ==========================================
# Features and Target
# ==========================================

X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# ==========================================
# Separate Numerical and Categorical Columns
# ==========================================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns

categorical_features = X.select_dtypes(include=["object"]).columns

# ==========================================
# Numerical Pipeline
# ==========================================

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

# ==========================================
# Categorical Pipeline
# ==========================================

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# ==========================================
# Combine Pipelines
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================
# Preprocess Data
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ==========================================
# Train Model
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Model...\n")

model.fit(X_train_processed, y_train)

print("Training Completed!")

# ==========================================
# Prediction
# ==========================================

predictions = model.predict(X_test_processed)

# ==========================================
# Evaluation
# ==========================================

rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("-" * 30)
print("RMSE :", round(rmse, 2))
print("R2 Score :", round(r2, 4))

# ==========================================
# Save Model
# ==========================================

with open("models/model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("models/preprocess.pkl", "wb") as file:
    pickle.dump(preprocessor, file)

print("\nFiles Saved Successfully!")
print("models/model.pkl")
print("models/preprocess.pkl")