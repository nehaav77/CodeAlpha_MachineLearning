# Task 1: Credit Scoring Model

## Objective
Predict an individual's creditworthiness using past financial data.

## Approach
This project uses classification algorithms (**Logistic Regression** and **Random Forest**) to predict whether a customer is creditworthy based on features like Income, Debt, Age, etc.

## Dataset
The project uses a clean dataset. You can either:
1.  **Use the included generator**: The script `generate_synthetic_data.py` will create a synthetic `credit_data.csv` automatically if one does not exist.
2.  **Use an external dataset**: You can download the [Credit Card Approvals Clean Data](https://www.kaggle.com/datasets/samuelcortinhas/credit-card-approval-clean-data) from Kaggle, rename it to `credit_data.csv`, and ensure the column names mimic the script's expectations (or modify the script primarily). for simplicity, using the generated data is recommended for testing.

## Files
- `credit_scoring_model.py`: Main script to train and evaluate the model.
- `generate_synthetic_data.py`: Helper script to generate synthetic data.
- `requirements.txt`: List of dependencies.

## How to Run

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the model:
    ```bash
    python credit_scoring_model.py
    ```
    *(This will automatically generate `credit_data.csv` if it's missing)*

## Results
The script outputs:
- Accuracy, Precision, Recall, F1-Score.
- ROC-AUC Score.
- Feature Importance (for Random Forest).
