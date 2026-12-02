"""Handwritten Character Recognition with a CNN

Author: TRAN Thi Ngoc Anh
Course: Deep Learning (Group 8)
Originally written as a Google Colab notebook.
"""

# TensorFlow and tf.keras
import tensorflow as tf
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import kagglehub

print(f"TensorFlow Version: {tf.__version__}")

# --- 1. DOWNLOAD DATA PROGRAMMATICALLY ---
print("Downloading handwritten characters dataset...")
path = kagglehub.dataset_download("vaibhao/handwritten-characters")
print("Path to dataset files:", path)

# --- 2. SETUP PATHS ---
train_dir = os.path.join(path, 'Train')
test_dir = os.path.join(path, 'Validation')

# --- 3. LOAD DATA ---
batch_size = 32
# Character images don't need to be 150x150. 32x32 saves massive amounts of memory and speeds up training.
img_height = 32
img_width = 32

print(f"\nLoading training data from: {train_dir}")
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    seed=123,
    color_mode='grayscale',
    image_size=(img_height, img_width),
    batch_size=batch_size)

print(f"Loading test/validation data from: {test_dir}")
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    seed=123,
    color_mode='grayscale',
    image_size=(img_height, img_width),
    batch_size=batch_size)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Found {num_classes} Classes: {class_names}")

# --- 4. REDUCE DATASET FOR FASTER TRAINING ---
FRACTION = 0.20 # Using 20% of the dataset

train_batches = tf.data.experimental.cardinality(train_ds).numpy()
test_batches = tf.data.experimental.cardinality(test_ds).numpy()

train_ds = train_ds.take(int(train_batches * FRACTION))
test_ds = test_ds.take(int(test_batches * FRACTION))

print(f"Reduced Train Batches: {int(train_batches * FRACTION)}, Reduced Test Batches: {int(test_batches * FRACTION)}")

# --- VISUALIZE ---
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
    for i in range(25):
        plt.subplot(5, 5, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        # Squeeze removes the channel dimension for grayscale (32, 32, 1) -> (32, 32)
        img_to_display = np.squeeze(images[i].numpy().astype("uint8"))
        plt.imshow(img_to_display, cmap='gray')
        plt.xlabel(class_names[labels[i]])
plt.suptitle("Sample Handwritten Characters", fontsize=16)
plt.show()

# --- 5. OPTIMIZE PERFORMANCE ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 6. BUILD MODEL (STABLE ARCHITECTURE) ---
print("\nBuilding OCR CNN Model...")
model = Sequential()

# Normalization
model.add(Rescaling(1./255, input_shape=(img_height, img_width, 1)))

# Feature Extraction (Removed he_uniform and BatchNormalization for stability)
model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))

# Classifier Layers
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(num_classes, activation='softmax'))

# Compile (Lowered learning rate to prevent Mode Collapse)
opt = Adam(learning_rate=0.0005)
model.compile(optimizer=opt,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- 7. TRAIN MODEL ---
# Increased patience to 5 to give the model time to learn the 39 classes
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

print("\nTraining Model...")
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=20,
    callbacks=[early_stop],
    verbose=1
)

# --- 8. COMPREHENSIVE EVALUATION ---
print("\n--- Unpacking Test Data for Analysis ---")
test_images_list = []
test_labels_list = []

for images, labels in test_ds:
    test_images_list.append(images.numpy())
    test_labels_list.append(labels.numpy())

x_test_all = np.concatenate(test_images_list)
y_test_all = np.concatenate(test_labels_list)

print("Generating predictions...")
predictions = model.predict(x_test_all, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

acc = np.mean(predicted_classes == y_test_all)
print(f'\nFinal Test Accuracy: {acc:.4f}')

print("\n--- Classification Report ---")
print(classification_report(y_test_all, predicted_classes, target_names=class_names, zero_division=0))

# Confusion Matrix Plot
print("--- Confusion Matrix ---")
cm = confusion_matrix(y_test_all, predicted_classes)

plt.figure(figsize=(15, 12)) # Larger figure since there are ~39 character classes
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', # Turned off individual annotations for readability
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix for OCR Model')
plt.show()

# Visualize Failures
mistake_indices = np.where(predicted_classes != y_test_all)[0]
print(f"\nTotal mistakes: {len(mistake_indices)} out of {len(y_test_all)} images")

if len(mistake_indices) > 0:
    print("Visualizing the first 5 errors:")
    plt.figure(figsize=(15, 4))

    for i in range(min(5, len(mistake_indices))):
        idx = mistake_indices[i]
        plt.subplot(1, 5, i + 1)

        img_to_display = np.squeeze(x_test_all[idx].astype("uint8"))
        plt.imshow(img_to_display, cmap='gray')

        true_label = class_names[y_test_all[idx]]
        pred_label = class_names[predicted_classes[idx]]

        plt.title(f"True: {true_label}\nPred: {pred_label}", color='red', fontsize=12)
        plt.axis('off')

    plt.tight_layout()
    plt.show()