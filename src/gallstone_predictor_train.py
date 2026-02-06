# ==============================================================================
# FINAL AND BEST-PERFORMING SCRIPT
# ==============================================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

# This ensures the main function is called only when the script is executed directly
# to prevent issues with parallel processing on Windows.
if __name__ == '__main__':
    # --- 1. Load the Original Raw Data ---
    file_path = r"C:\Users\hp\OneDrive\Desktop\gallstone_predictor\gallstone-1\dataset-uci.csv"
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

    # --- 4. Hyperparameter Tuning & Imbalance Handling ---

    # Handle Class Imbalance
    value_counts = y_train.value_counts()
    scale_pos_weight = 1 # Default value
    if 1 in value_counts and 0 in value_counts and value_counts[1] > 0:
        scale_pos_weight = value_counts[0] / value_counts[1]
    print(f"Calculated scale_pos_weight for imbalance: {scale_pos_weight:.2f}")

    xgb_model = xgb.XGBClassifier(
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )

    param_grid = {
        'classifier__n_estimators': [100, 200, 300, 400],
        'classifier__max_depth': [3, 4, 5, 6, 7],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9, 1.0]
    }

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', xgb_model)
    ])

    print("\n--- Starting Hyperparameter Search (this may take a few minutes)... ---")
    # NOTE: Changed n_jobs to 1 to prevent the Windows-specific error.
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=50,
        cv=5,
        scoring='roc_auc',
        n_jobs=1,
        random_state=42,
        verbose=1
    )

    random_search.fit(X_train, y_train)

    print("\n--- Search Complete ---")
    print(f"Best parameters found: {random_search.best_params_}")
    print(f"Best cross-validation AUC-ROC score: {random_search.best_score_:.4f}")

    best_model_pipeline = random_search.best_estimator_

    y_pred = best_model_pipeline.predict(X_test)
    y_proba = best_model_pipeline.predict_proba(X_test)[:, 1]

    print("\n--- Final Model Evaluation on Test Set ---")
    print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
    print(f"AUC-ROC Score: {roc_auc_score(y_test, y_proba):.4f}")

    # --- 5. Save the Final, TUNED Model and Data ---
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    joblib.dump(best_model_pipeline, 'saved_models/gallstone_pipeline.pkl')
    print(f"\n✅ Best TUNED model saved to 'saved_models/gallstone_pipeline.pkl'")

    X_train.to_csv('data/X_train_for_shap.csv', index=False)
    print("✅ Training data saved to 'data/X_train_for_shap.csv'")