"""Song Emotion Classification with Neural Networks

Author: TRAN Thi Ngoc Anh
Originally written as a Google Colab notebook.
"""

"""
MultiLayerANN_AcousticFeatures.py
Target: Predict song emotion (Relax, Happy, Sad, Angry)
"""

import tensorflow as tf #TensorFlow library is used for deep learning and machine learning tasks
from tensorflow import keras #Keras module from TensorFlow, which is a high-level API for building neural networks
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns #Seaborn is a statistical data visualization library
import time #Python module time allows tracking the execution time of code, pausing execution, and working with timestamps
from sklearn.model_selection import StratifiedKFold #cross-validation technique that
#ensures each fold maintains the same distribution of target labels as the entire dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler #StandardScaler is used for feature scaling
#It standardizes features by removing the mean and scaling them to unit variance (i.e., z = (x - mean) / std)
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder #LabelEncoder converts categorical labels (strings) into numerical values for machine learning models

# --- 1. IMPORT DATASET ---
# Load the music dataset
data_path = 'data/Acoustic Features.csv'
df = pd.read_csv(data_path)

# Separate Features (X) and Target (y)
# The first column 'Class' contains the emotion labels
x_data = df.drop('Class', axis=1).values
y_data = df['Class'].values

print(f"Features shape: {x_data.shape}") # Should be (400, 50)
print(f"Labels shape: {y_data.shape}")

# --- 2. PREPROCESSING ---
# Encode emotion names into numerical integers (0, 1, 2, 3)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_data)
num_classes = len(label_encoder.classes_)

# Scale features to ensure high-accuracy training
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_data)

# Split into 70% Training and 30% Validation
x_train, x_valid, y_train, y_valid = train_test_split(x_scaled, y_encoded, test_size=0.3, random_state=26)

import tensorflow as tf
from tensorflow import keras
import numpy as np

"""# **SECTION FOR SINGLE-LAYER NEURAL NETWORK (MODEL 1)**"""

model_1 = keras.Sequential([
    keras.layers.Input(shape=(50,)), # Using Input object to prevent UserWarnings
    keras.layers.Dense(32, activation='relu', kernel_initializer='he_normal'),
    keras.layers.Dense(num_classes, activation='softmax')
])

model_1.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# verbose=1 shows the Epoch 1/50 progress you requested
print("\n--- Training Model 1 ---")
history_1 = model_1.fit(x_train, y_train, epochs=50, validation_data=(x_valid, y_valid), batch_size=32, verbose=1)

# Evaluate and calculate Score for Model 1
y_pred_probs_1 = model_1.predict(x_valid)
y_predicted_1 = np.argmax(y_pred_probs_1, axis=1)
score_1 = np.mean(y_predicted_1 == y_valid)
print(f'\nAccuracy on validation (Model 1): {score_1:.4f}')

import tensorflow as tf
from tensorflow import keras
import numpy as np

"""# **SECTION FOR MULTI-LAYER NEURAL NETWORK (MODEL 2)**"""

model_2 = keras.Sequential([
    keras.layers.Input(shape=(50,)),
    keras.layers.Dense(64, activation='relu', kernel_initializer='he_normal'),
    keras.layers.Dense(32, activation='relu', kernel_initializer='he_normal'),
    keras.layers.Dense(num_classes, activation='softmax')
])

model_2.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n--- Training Model 2 ---")
history_2 = model_2.fit(x_train, y_train, epochs=50, validation_data=(x_valid, y_valid), batch_size=32, verbose=1)

# Evaluate and calculate Score for Model 2
y_pred_probs_2 = model_2.predict(x_valid)
y_predicted_2 = np.argmax(y_pred_probs_2, axis=1)
score_2 = np.mean(y_predicted_2 == y_valid)
print(f'\nAccuracy on validation (Model 2): {score_2:.4f}')

import tensorflow as tf
from tensorflow import keras
import numpy as np

"""# **SECTION FOR MULTI-LAYER NEURAL NETWORK WITH DROPOUT (MODEL 3)**"""

model_3 = keras.Sequential([
    keras.layers.Input(shape=(50,)),
    keras.layers.Dense(128, activation='relu', kernel_initializer='he_normal'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu', kernel_initializer='he_normal'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(num_classes, activation='softmax')
])

model_3.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n--- Training Model 3 ---")
history_3 = model_3.fit(x_train, y_train, epochs=50, validation_data=(x_valid, y_valid), batch_size=32, verbose=1)

# Evaluate and calculate Score for Model 3
y_pred_probs_3 = model_3.predict(x_valid)
y_predicted_3 = np.argmax(y_pred_probs_3, axis=1)
score_3 = np.mean(y_predicted_3 == y_valid)
print(f'\nAccuracy on validation (Model 3): {score_3:.4f}')

"""# **FINAL SELECTION & PREDICTION SUMMARY**"""
# Determine the most accurate model
scores = [score_1, score_2, score_3]
histories = [history_1, history_2, history_3]
predictions = [y_predicted_1, y_predicted_2, y_predicted_3]
best_idx = np.argmax(scores) # Finds index of the highest score
best_model_name = f"Model {best_idx + 1}"
best_history = histories[best_idx]
best_predictions = predictions[best_idx]

print(f"\n======================================")
print(f"THE WINNER IS: {best_model_name}")
print(f"FINAL VALIDATION ACCURACY: {scores[best_idx]:.4f}")
print(f"======================================")

# PLOT RESULTS (Accuracy, Loss, and Confusion Matrix)
# We use (1, 3) layout to fit the Loss plot you requested
plt.figure(figsize=(18, 5))

# Plot A: Accuracy
plt.subplot(1, 3, 1)
plt.plot(best_history.history['accuracy'], label='Train')
plt.plot(best_history.history['val_accuracy'], label='Val')
plt.title(f'Accuracy ({best_model_name})')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Plot B: Loss (Added as requested)
plt.subplot(1, 3, 2)
plt.plot(best_history.history['loss'], label='Train')
plt.plot(best_history.history['val_loss'], label='Val')
plt.title(f'Loss ({best_model_name})')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot C: Confusion Matrix
plt.subplot(1, 3, 3)
cm = confusion_matrix(y_valid, best_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title(f'Confusion Matrix ({best_model_name})')

plt.tight_layout()
plt.show()

# TEXT REPORT
print(f"\n--- Detailed Classification Report ({best_model_name}) ---")
print(classification_report(y_valid, best_predictions, target_names=label_encoder.classes_))

# SHOW MISTAKES
mistake_indices = np.where(best_predictions != y_valid)[0]
if len(mistake_indices) > 0:
    print(f"\n--- Sample Failures (First 5 out of {len(mistake_indices)}) ---")
    actual_text = label_encoder.inverse_transform(y_valid[mistake_indices])
    pred_text = label_encoder.inverse_transform(best_predictions[mistake_indices])

    mistakes_df = pd.DataFrame({
        'Original Index': mistake_indices,
        'Actual': actual_text,
        'Predicted': pred_text
    })
    print(mistakes_df.head(5))

