# Task 4: Disease Prediction from Medical Data

## Objective
Predict the possibility of diseases based on patient data using classification techniques.

## Approach
This project applies **Support Vector Machine (SVM)** and **Random Forest** algorithms to predict disease presence.

## Dataset
- **Breast Cancer Wisconsin (Diagnostic) Dataset**: This widely used dataset is loaded directly from `sklearn.datasets`. It contains features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass.

## Files
- `disease_prediction.py`: Main script.
- `requirements.txt`: Dependencies.

## How to Run

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the script:
    ```bash
    python disease_prediction.py
    ```

## Models Used
- **SVM**: Effective for high-dimensional spaces (like this dataset with 30 features).
- **Random Forest**: Robust ensemble method that handles non-linear relationships well.
