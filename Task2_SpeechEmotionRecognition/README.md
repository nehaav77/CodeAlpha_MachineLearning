# Task 2: Emotion Recognition from Speech

## Objective
Recognize human emotions (e.g., happy, angry, sad) from speech audio using Deep Learning (CNN/Dense Neural Networks) and MFCC features.

## Approach
1.  **Feature Extraction**: Extract MFCCs (Mel-Frequency Cepstral Coefficients) from audio files using `librosa`.
2.  **Modeling**: Use a Neural Network (Deep Learning) built with TensorFlow/Keras to classify these features into emotion categories.

## Dataset: RAVDESS
This project uses the **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset. It cannot be included directly due to size.

**How to setup the data:**
1.  **Download**: Go to [RAVDESS on Zenodo](https://zenodo.org/record/1188976).
2.  **Extract**: Download the `Audio_Speech_Actors_01-24.zip`.
3.  **Place**: Extract the contents into a folder named `RAVDESS_Audio` inside this directory.
    - Structure should look like:
      ```
      Task2_SpeechEmotionRecognition/
      ├── emotion_recognition.py
      ├── RAVDESS_Audio/
      │   ├── Actor_01/
      │   │   ├── 03-01-01-01-01-01-01.wav
      │   │   └── ...
      │   ├── Actor_02/
      │   └── ...
      ```

## Files
- `emotion_recognition.py`: Main script.
- `requirements.txt`: Dependencies.

## How to Run

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the script:
    ```bash
    python emotion_recognition.py
    ```

*Note: If the dataset is not found, the script will generate random mock data just to demonstrate that the code runs without errors.*
