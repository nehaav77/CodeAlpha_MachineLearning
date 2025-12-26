import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def load_and_preprocess_data():
    """
    Load MNIST data and preprocess it for the CNN.
    """
    print("Loading MNIST dataset...")
    # MNIST contains digits 0-9. For letters, one would use EMNIST.
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Reshape to (batch, height, width, channels)
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
    
    # Normalize to 0-1 range
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255
    
    # Convert class vectors to binary class matrices (one-hot)
    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)
    
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    
    return (x_train, y_train_cat, y_train), (x_test, y_test_cat, y_test)

def build_model():
    """
    Build a Convolutional Neural Network (CNN).
    """
    model = Sequential()
    
    # 1. Convolutional Layer: Extracts features (edges, curves)
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # 2. Convolutional Layer: Extracts complex features
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # 3. Flatten and Dense Layers
    model.add(Dropout(0.25))
    model.add(Flatten()) # Convert 2D maps to 1D vector
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax')) # Output layer for 10 digits
    
    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])
    return model

def plot_confusion_matrix(y_true, y_pred_classes):
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred_classes)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

def main():
    print("Starting Handwritten Character Recognition Task...")
    
    # 1. Load Data
    # Modified to return raw labels too for confusion matrix
    (x_train, y_train_cat, y_train_raw), (x_test, y_test_cat, y_test_raw) = load_and_preprocess_data()
    
    # 2. Build Model
    model = build_model()
    model.summary()
    
    # 3. Train
    print("Training model...")
    batch_size = 128
    epochs = 5 
    
    # Using x_test as validation data here for simplicity as per common MNIST examples
    history = model.fit(x_train, y_train_cat,
                        batch_size=batch_size,
                        epochs=epochs,
                        verbose=1,
                        validation_data=(x_test, y_test_cat))
    
    # 4. Detailed Evaluation
    print("\n--- Model Evaluation ---")
    
    # Train Accuracy
    train_loss, train_acc = model.evaluate(x_train, y_train_cat, verbose=0)
    print(f"Training Accuracy:   {train_acc*100:.2f}%")
    
    # Validation/Test Accuracy (Here they are the same split)
    val_loss, val_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test/Val Accuracy:   {val_acc*100:.2f}%")
    
    # 5. Confusion Matrix
    print("\nGenerating Confusion Matrix...")
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y_test_raw, y_pred_classes))
    
    print("Displaying Confusion Matrix plot...")
    plot_confusion_matrix(y_test_raw, y_pred_classes)
    
    # 6. Save Model
    model.save('mnist_cnn_model.h5')
    print("Model saved to mnist_cnn_model.h5")

if __name__ == "__main__":
    main()
