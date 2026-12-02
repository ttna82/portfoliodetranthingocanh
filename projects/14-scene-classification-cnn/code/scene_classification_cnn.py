"""Image Classification with a CNN (Intel scenes, 6 classes)

Author: TRAN Thi Ngoc Anh
Originally written as a Google Colab notebook.
"""

# TensorFlow and tf.keras
import tensorflow as tf
import os

# Helper libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print(tf.__version__)

from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling
from tensorflow.keras.optimizers import Adam # Adam is generally better/faster for complex color images than SGD

# 1. SETUP PATHS
# Assumes you have extracted the dataset to a folder named 'intel-image-classification'
# Update these paths to where your actual folders are located
train_dir = 'intel-image-classification/seg_train/seg_train'
test_dir = 'intel-image-classification/seg_test/seg_test'

import kagglehub
import tensorflow as tf
import os

# 2. DOWNLOAD DATA PROGRAMMATICALLY
# This downloads the dataset from the URL 'https://www.kaggle.com/datasets/puneet6060/intel-image-classification'
# and returns the local path where it was saved.
print("Downloading dataset...")
path = kagglehub.dataset_download("puneet6060/intel-image-classification")
print("Path to dataset files:", path)

# SETUP PATHS
# The download path typically contains the folders 'seg_train', 'seg_test', and 'seg_pred'
train_dir = os.path.join(path, 'seg_train', 'seg_train')
test_dir = os.path.join(path, 'seg_test', 'seg_test')

# LOAD DATA
batch_size = 32
img_height = 150
img_width = 150

print(f"Loading training data from: {train_dir}")
train_ds = tf.keras.utils.image_dataset_from_directory(
  train_dir,
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)

print(f"Loading test data from: {test_dir}")
test_ds = tf.keras.utils.image_dataset_from_directory(
  test_dir,
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)

class_names = train_ds.class_names
print("Class names:", class_names)
# Should be: ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# 3. VISUALIZE
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1): # Take one batch to visualize
    for i in range(25):
        plt.subplot(5, 5, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        # Convert tensor to numpy and cast to uint8 for display
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.xlabel(class_names[labels[i]])
plt.show()

# 4. OPTIMIZE PERFORMANCE
# caches data in memory to speed up training
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 5. BUILD MODEL  ---
print("Building Model...")
model = Sequential()

# A. Normalization: Converts 0-255 RGB pixels to 0-1 range automatically
model.add(Rescaling(1./255, input_shape=(150, 150, 3)))

# B. Convolutional Blocks (Feature Extraction)
# Block 1
model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
model.add(MaxPooling2D((2, 2)))

# Block 2
model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
model.add(MaxPooling2D((2, 2)))

# Block 3 (Deeper layer for complex patterns like buildings/forests)
model.add(Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
model.add(MaxPooling2D((2, 2)))

# C. Classifier Layers
model.add(Flatten())
model.add(Dense(128, activation='relu', kernel_initializer='he_uniform'))
model.add(Dropout(0.5)) # Critical: Prevents memorizing the training data
model.add(Dense(6, activation='softmax')) # 6 Classes

# D. Compile
# Adam is superior to SGD for this specific image dataset
opt = Adam(learning_rate=0.001)
model.compile(optimizer=opt,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- 6. TRAIN MODEL ---
print("Training Model...")
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=15,  # 15 epochs is usually the sweet spot for this data
    verbose=1
)

# --- 7. COMPREHENSIVE EVALUATION ---

# A. Unpack the Test Data (Crucial for visualization)
# We pull all images out of the batches so we can plot specific errors later
print("\n--- Unpacking Test Data for Analysis ---")
test_images_list = []
test_labels_list = []

for images, labels in test_ds:
    test_images_list.append(images.numpy())
    test_labels_list.append(labels.numpy())

# Concatenate into single numpy arrays
x_test_all = np.concatenate(test_images_list)
y_test_all = np.concatenate(test_labels_list)

# B. Generate Predictions
print("Generating predictions...")
predictions = model.predict(x_test_all, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

# C. Basic Score
acc = np.mean(predicted_classes == y_test_all)
print(f'\nFinal Test Accuracy: {acc:.4f}')

# D. Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test_all, predicted_classes, target_names=class_names))

# E. Confusion Matrix Plot
print("--- Confusion Matrix ---")
cm = confusion_matrix(y_test_all, predicted_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# F. Visualize Failures (Fixed)
mistake_indices = np.where(predicted_classes != y_test_all)[0]
print(f"\nTotal mistakes: {len(mistake_indices)} out of {len(y_test_all)} images")

if len(mistake_indices) > 0:
    print("Visualizing the first 5 errors:")
    plt.figure(figsize=(15, 4))

    for i in range(min(5, len(mistake_indices))):
        idx = mistake_indices[i]
        plt.subplot(1, 5, i + 1)

        # Display image (must be uint8)
        plt.imshow(x_test_all[idx].astype("uint8"))

        # Labels
        true_label = class_names[y_test_all[idx]]
        pred_label = class_names[predicted_classes[idx]]

        plt.title(f"True: {true_label}\nPred: {pred_label}", color='red', fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    plt.show()
