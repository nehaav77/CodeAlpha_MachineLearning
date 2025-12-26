import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Constants
DATA_FILE = 'credit_data.csv'

def load_data():
    """Check if data exists, if not generate it."""
    if not os.path.exists(DATA_FILE):
        print(f"'{DATA_FILE}' not found. Generating synthetic data...")
        try:
            import generate_synthetic_data
            generate_synthetic_data.create_synthetic_dataset(DATA_FILE)
        except ImportError:
            print("Error: Could not generate data. Please ensure generate_synthetic_data.py exists.")
            sys.exit(1)
    
    return pd.read_csv(DATA_FILE)

def preprocess_data(df):
    """
    Handle missing values, scale features.
    """
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        print("Handling missing values...")
        df.fillna(df.mean(), inplace=True)

    X = df.drop('IsCreditworthy', axis=1)
    y = df['IsCreditworthy']

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, X.columns

def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """
    Train multiple models and evaluate them.
    """
    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        print(f"--- {name} Results ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        if y_prob is not None:
            print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
        
        # Feature Importance for Random Forest
        if name == "Random Forest":
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            print("\nFeature Ranking:")
            for f in range(X_train.shape[1]):
                print(f"{f+1}. {feature_names[indices[f]]} ({importances[indices[f]]:.4f})")

def main():
    print("Starting Credit Scoring Model Task...")
    
    # 1. Load Data
    df = load_data()
    print(f"Data Loaded: {df.shape}")
    print(df.head())
    
    # 2. Preprocess
    X, y, feature_names = preprocess_data(df)
    
    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train & Evaluate
    train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)
    
    print("\nTask Completed Successfully.")

if __name__ == "__main__":
    main()
