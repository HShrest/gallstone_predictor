# train_model.py

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# --- 1. Load the Original Raw Data ---
# Using relative path assuming script is run from project root
file_path = os.path.join("gallstone-1", "dataset-uci.csv")
if not os.path.exists(file_path):
    # Fallback/Debug: print if not found
    print(f"Warning: File not found at {file_path}")

df = pd.read_csv(file_path)
target_col = 'Gallstone Status'

print("Data loaded. Verifying target variable format:")
print(df[target_col].value_counts())

# --- 2. Clean Data ---
numerical_features = [
    'Age', 'Body Mass Index (BMI)', 'Total Body Water (TBW)',
    'Visceral Fat Rating (VFR)', 'Glucose', 'Total Cholesterol (TC)',
    'Low Density Lipoprotein (LDL)', 'High Density Lipoprotein (HDL)', 'Triglyceride',
    'Aspartat Aminotransferaz (AST)', 'Alanin Aminotransferaz (ALT)',
    'Alkaline Phosphatase (ALP)'
]
categorical_features = ['Gender']

for col in numerical_features:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)
for col in categorical_features:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)
print("\nData cleaning complete.")

# --- 3. Prepare for Training ---
X = df[numerical_features + categorical_features]
y = df[target_col]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 4. Train and Evaluate Models ---
pipelines = {
    'XGBoost': Pipeline([('preprocessor', preprocessor), ('classifier', xgb.XGBClassifier(eval_metric='logloss', random_state=42))])
}

for name, pipe in pipelines.items():
    print(f"--- Training {name} ---\n")
    pipe.fit(X_train, y_train)
    print(f"--- {name} training complete ---\n")

# --- 5. Save the Final Model and Data ---
best_model_pipeline = pipelines['XGBoost']

os.makedirs('saved_models', exist_ok=True)
os.makedirs('data', exist_ok=True)

joblib.dump(best_model_pipeline, 'saved_models/gallstone_pipeline.pkl')
print(f"✅ Model saved to 'saved_models/gallstone_pipeline.pkl'")

X_train.to_csv('data/X_train_for_shap.csv', index=False)
print("✅ Training data saved to 'data/X_train_for_shap.csv'")
