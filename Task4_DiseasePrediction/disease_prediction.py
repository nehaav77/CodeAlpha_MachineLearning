import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def load_data():
    """
    Load Breast Cancer dataset from sklearn.
    """
    print("Loading Breast Cancer Wisconsin dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target # 0 = malignant, 1 = benign
    return df


def train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Train SVM and Random Forest models and evaluate on Train, Validation, and Test sets.
    """
    
    models = {
        "Support Vector Machine (SVM)": SVC(kernel='linear', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        y_pred_test = model.predict(X_test)
        
        # Accuracies
        train_acc = accuracy_score(y_train, y_pred_train)
        val_acc = accuracy_score(y_val, y_pred_val)
        test_acc = accuracy_score(y_test, y_pred_test)
        
        print(f"Training Accuracy:   {train_acc*100:.2f}%")
        print(f"Validation Accuracy: {val_acc*100:.2f}%")
        print(f"Test Accuracy:       {test_acc*100:.2f}%")
        
        print(f"\nClassification Report ({name} - Test Set):")
        print(classification_report(y_test, y_pred_test))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred_test)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False)
        plt.title(f'Confusion Matrix: {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

def main():
    print("Starting Disease Prediction Task...")
    
    # 1. Load Data
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(df.head())
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 2. Preprocess (Scale data for SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Split: Train (70%), Val (15%), Test (15%)
    # First split: Train (70%), Temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    
    # Second split: Val (50% of 30% = 15%), Test (50% of 30% = 15%)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    print(f"Data Split -> Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # 4. Train & Evaluate
    train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test)
    
    print("\nTask Completed Successfully.")

if __name__ == "__main__":
    main()
