import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

def create_synthetic_dataset(filename='credit_data.csv', n_samples=1000):
    """
    Generates a synthetic credit scoring dataset for demonstration purposes.
    """
    print(f"Generating synthetic credit data...")
    
    # Generate random classification data
    X, y = make_classification(n_samples=n_samples, n_features=10, n_informative=5, n_redundant=0, random_state=42)
    
    # Convert to DataFrame
    df = pd.DataFrame(X)
    
    # Map generic features to realistic credit names and scales
    # Note: These valid transformations are just for display purposes
    data = pd.DataFrame()
    data['Income'] = np.abs(df[0] * 10000 + 50000).round(2)
    data['Debt'] = np.abs(df[1] * 5000 + 2000).round(2)
    data['Age'] = np.abs(df[2] * 15 + 30).astype(int)
    data['YearsEmployed'] = np.abs(df[3] * 5 + 3).round(1)
    data['CreditScore'] = np.abs(df[4] * 50 + 600).astype(int).clip(300, 850)
    data['Defaults'] = (df[5] > 0).astype(int)
    data['AccountBalance'] = np.abs(df[6] * 10000).round(2)
    
    # Target: 0 = High Risk, 1 = Low Risk (Creditworthy)
    data['IsCreditworthy'] = y
    
    # Save to CSV
    data.to_csv(filename, index=False)
    print(f"Dataset saved to {filename}")

if __name__ == "__main__":
    create_synthetic_dataset()
