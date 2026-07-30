import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns

# ==========================================
# Task 1: Data Understanding
# ==========================================
# Update this path to where you extracted the Kaggle dataset
dataset_dir = "path_to_your_extracted_dataset" 
train_dir = os.path.join(dataset_dir, 'train') 

# 1 & 2. Load dataset and display folder structure
print("Folder Structure:")
for root, dirs, files in os.walk(dataset_dir):
    level = root.replace(dataset_dir, '').count(os.sep)
    indent = ' ' * 4 * (level)
    print(f"{indent}{os.path.basename(root)}/ (Files: {len(files)})")

# 3. Display five sample images
try:
    sample_cats = [os.path.join(train_dir, 'cats', f) for f in os.listdir(os.path.join(train_dir, 'cats'))[:2]]
    sample_dogs = [os.path.join(train_dir, 'dogs', f) for f in os.listdir(os.path.join(train_dir, 'dogs'))[:3]]
    sample_images = sample_cats + sample_dogs
    sample_labels = ['Cat', 'Cat', 'Dog', 'Dog', 'Dog']

    plt.figure(figsize=(12, 4))
    for i, (img_path, label) in enumerate(zip(sample_images, sample_labels)):
        plt.subplot(1, 5, i+1)
        img = mpimg.imread(img_path)
        plt.imshow(img)
        plt.title(label)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
except FileNotFoundError:
    print("Dataset path not found. Please update 'dataset_dir' with the correct path.")

# 4. Identify details
num_classes = 2 # Cats and Dogs
image_dimensions = "Varies (Will be resized to 128x128)"
total_images = sum([len(files) for r, d, files in os.walk(dataset_dir) if files])

print("\n--- Dataset Details ---")
print(f"Number of classes: {num_classes}")
print(f"Image dimensions: {image_dimensions}")
print(f"Total number of images: {total_images}")

# ==========================================
# Task 2: Data Preprocessing
# ==========================================
# Resize to 128x128, normalize 0-1, and split 80% Training / 20% Testing
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

print("\nLoading Training Data (80%):")
train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

print("\nLoading Testing Data (20%):")
test_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# ==========================================
# Task 3: Model Development
# ==========================================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("\nStarting Model Training for 10 Epochs...")
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=test_generator
)

# ==========================================
# Task 4: Model Evaluation
# ==========================================
# Generate predictions
print("\nEvaluating Model...")
Y_pred = model.predict(test_generator)
y_pred = np.where(Y_pred > 0.5, 1, 0)
y_true = test_generator.classes

# Metrics
print("\n--- Evaluation Metrics ---")
print(f"Test Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall: {recall_score(y_true, y_pred):.4f}")
print(f"F1-Score: {f1_score(y_true, y_pred):.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()

# Accuracy vs Epoch Graph
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.title('Accuracy vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss vs Epoch Graph
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Loss vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()