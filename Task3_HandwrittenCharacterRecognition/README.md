# Task 3: Handwritten Character Recognition

## Objective
Identify handwritten characters (digits) using image processing and deep learning.

## Approach
This project uses a **Convolutional Neural Network (CNN)** trained on the **MNIST** dataset to classify handwritten digits (0-9).

## Dataset
- **MNIST**: The dataset is automatically downloaded by the script via the `tensorflow.keras.datasets.mnist` API. It consists of 60,000 training images and 10,000 testing images of handwritten digits.

## Files
- `character_recognition.py`: Main script to train the CNN.
- `requirements.txt`: Dependencies.

## How to Run
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the script:
    ```bash
    python character_recognition.py
    ```

## Model Architecture
- **Conv2D + MaxPool**: Feature extraction layers.
- **Dropout**: Regularization to prevent overfitting.
- **Ag**: Fully connected layers for classification.
