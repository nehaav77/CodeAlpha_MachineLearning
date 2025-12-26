import librosa
import numpy as np
import os
import sys
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical

# Constants
# Constants
# Use path relative to this script file to ensure it works from any CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "RAVDESS_Audio")


def extract_features(data, sample_rate):
    """
    Extract MFCC features from an audio time series directly.
    """
    try:
        mfccs = librosa.feature.mfcc(y=data, sr=sample_rate, n_mfcc=40)
        mfccs_processed = np.mean(mfccs.T, axis=0) # Average over time
        return mfccs_processed
    except Exception as e:
        print(f"Error processing features: {e}")
        return None

# unique data augmentation functions
def noise(data):
    noise_amp = 0.035 * np.random.uniform() * np.amax(data)
    data = data + noise_amp * np.random.normal(size=data.shape[0])
    return data

def stretch(data, rate=0.8):
    return librosa.effects.time_stretch(y=data, rate=rate)

def pitch(data, sampling_rate, pitch_factor=0.7):
    return librosa.effects.pitch_shift(y=data, sr=sampling_rate, n_steps=pitch_factor)

def load_data(data_path):
    """
    Load data with augmentation.
    """
    X = []
    y = []
    
    abs_path = os.path.abspath(data_path)
    print(f"Looking for data in: {abs_path}")
    
    if not os.path.exists(data_path):
        print(f"Dataset path '{abs_path}' does not exist.")
        return np.array(X), np.array(y)

    print(f"Scanning directory structure...")
    pattern = os.path.join(data_path, "**", "*.wav")
    files = glob.glob(pattern, recursive=True)
    
    if not files:
        print("No .wav files found recursively.")
        return np.array(X), np.array(y)

    total_files = len(files)
    print(f"Found {total_files} .wav files. Processing with Augmentation...")
    
    count = 0
    for file in files:
        file_name = os.path.basename(file)
        parts = file_name.split("-")
        if len(parts) < 3:
            continue
            
        emotion = int(parts[2]) 
        emotions = {
            1: 'neutral', 2: 'calm', 3: 'happy', 4: 'sad',
            5: 'angry', 6: 'fearful', 7: 'disgust', 8: 'surprised'
        }
        label = emotions.get(emotion, 'unknown')
        
        # Load audio once
        try:
            data, sample_rate = librosa.load(file, duration=2.5, offset=0.6)
            
            # 1. Original
            res1 = extract_features(data, sample_rate)
            if res1 is not None:
                X.append(res1)
                y.append(label)
            
            # 2. Noise
            noise_data = noise(data)
            res2 = extract_features(noise_data, sample_rate)
            if res2 is not None:
                X.append(res2)
                y.append(label)
                
            # 3. Stretch
            stretch_data = stretch(data)
            res3 = extract_features(stretch_data, sample_rate)
            if res3 is not None:
                X.append(res3)
                y.append(label)
            
            # 4. Pitch
            pitch_data = pitch(data, sample_rate)
            res4 = extract_features(pitch_data, sample_rate)
            if res4 is not None:
                X.append(res4)
                y.append(label)
                
            count += 1
            if count % 50 == 0:
                print(f"Processed {count}/{total_files} files (x4 augmented)...")
                
        except Exception as e:
            print(f"Error loading {file}: {e}")
            continue

    return np.array(X), np.array(y)

from tensorflow.keras.layers import Dense, Dropout, Activation, Conv1D, MaxPooling1D, Flatten

def build_model(input_shape, num_classes):
    """
    Build a 1D CNN for classification, which is better for sequential audio data (MFCCs).
    """
    model = Sequential()
    
    # 1st Conv1D Layer
    model.add(Conv1D(64, kernel_size=3, padding='same', activation='relu', input_shape=(input_shape, 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    
    # 2nd Conv1D Layer
    model.add(Conv1D(128, kernel_size=3, padding='same', activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    
    # 3rd Conv1D Layer
    model.add(Conv1D(256, kernel_size=3, padding='same', activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    
    model.add(Flatten())
    
    # Dense Layers
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def main():
    print("Starting Speech Emotion Recognition Task...")
    
    # 1. Load Data
    X, y = load_data(DATASET_PATH)
    
    if len(X) == 0:
        print("ERROR: No data found. Please check your dataset path and ensuring extracted files are present.")
        print(f"Target directory: {os.path.abspath(DATASET_PATH)}")
        return # Exit, do not use mock data
    
    # 2. Encode Labels
    lb = LabelEncoder()
    y_encoded = to_categorical(lb.fit_transform(y))
    
    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Reshape for CNN: (batch, steps, features) -> here steps=40 (MFCCs), features=1 
    # OR steps=1, features=40 depending on how we treat it. 
    # Standard 1D CNN expectation: (batch_size, time_steps, features)
    # Our data is (batch, 40). Let's treat it as 40 time steps, 1 feature.
    X_train = np.expand_dims(X_train, axis=2)
    X_test = np.expand_dims(X_test, axis=2)
    
    # 4. Build & Train Model
    print(f"Training model on {len(X_train)} samples, validating on {len(X_test)} samples...")
    # input_shape is now 40 (since we expanded dims to (40, 1) inside build_model we pass 40)
    model = build_model(X_train.shape[1], y_encoded.shape[1])
    
    history = model.fit(X_train, y_train, batch_size=32, epochs=50, validation_data=(X_test, y_test), verbose=1)
    
    # 5. Evaluate
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    print("\n--- Model Performance ---")
    print(f"Training Accuracy:   {train_acc*100:.2f}%")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    print(f"Test Accuracy:       {test_acc*100:.2f}%")
    
    # Save model
    model.save(os.path.join(SCRIPT_DIR, 'emotion_model.h5'))
    print(f"Model saved to {os.path.join(SCRIPT_DIR, 'emotion_model.h5')}")

if __name__ == "__main__":
    main()
