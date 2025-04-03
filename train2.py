#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import Libraries
import os
import glob
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np

# Define Paths
dataset_dir = "Alzheimer_s Dataset/train"  # Root folder containing class folders

# Adjust class names to match actual folder names
classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]

# Load Data with Correct Folder Names
image_paths, labels = [], []

for class_label, class_name in enumerate(classes):
    class_dir = os.path.join(dataset_dir, class_name)

    # Check if the folder exists
    if not os.path.exists(class_dir):
        print(f"Error: Folder {class_dir} does not exist.")
        continue

    # Support multiple image formats
    image_extensions = ['jpg', 'jpeg', 'png']
    files = []
    for ext in image_extensions:
        files.extend(glob.glob(f"{class_dir}/*.{ext}"))

    # Debug: Print number of files found per class
    print(f"Class: {class_name}, Files Found: {len(files)}")

    # Append file paths and labels
    for file_path in files:
        image_paths.append(file_path)
        labels.append(class_label)

# Check if images are loaded
if len(image_paths) == 0:
    raise ValueError("No images found. Check dataset folder names or file paths.")

# Split Dataset
train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

# Debugging: Print dataset sizes
print(f"Total images: {len(image_paths)}")
print(f"Training images: {len(train_paths)}, Testing images: {len(test_paths)}")


# In[2]:


import tensorflow as tf
from tensorflow.keras.preprocessing.image import mageDataGenerator
from sklearn.preprocessing import LabelBinarizer

# Normalize image paths and labels
train_paths = np.array(train_paths)
test_paths = np.array(test_paths)

# One-hot encode the labels
label_binarizer = LabelBinarizer()
train_labels = label_binarizer.fit_transform(train_labels)
test_labels = label_binarizer.transform(test_labels)

# Preprocessing Function for Images
IMG_HEIGHT, IMG_WIDTH = 224, 224

def preprocess_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = image / 255.0  # Normalize to [0, 1]
    return image


# In[3]:


# Load Dataset
def load_dataset(image_paths, labels):
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(lambda x, y: (preprocess_image(x), y))
    return dataset

# Prepare Train and Test Datasets
train_dataset = load_dataset(train_paths, train_labels)
test_dataset = load_dataset(test_paths, test_labels)

# Batch and Shuffle the Datasets
BATCH_SIZE = 32
train_dataset = train_dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# In[4]:


from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import layers, models
import tensorflow as tf

def hybrid_InceptionV3_CNN():
    # Load InceptionV3 model with pretrained weights (without the fully connected top layers)
    InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))

    # Define the CNN model (Mimicking transfer learning)
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(classes), activation='softmax')  # Number of classes
    ])
    return model

# Build and summarize the model
model = hybrid_InceptionV3_CNN()



# In[ ]:


from tensorflow.keras.optimizers import Adam

# Compile the Model
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the Model
EPOCHS = 15

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=EPOCHS
)

# In[6]:


# Save the Model
model.save("Final_alzheimers_detection_model.h5")


# In[7]:


"""# Evaluation"""

# Plot Accuracy and Loss
import matplotlib.pyplot as plt

loss, accuracy = model.evaluate(test_dataset)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

def plot_history(history):
    plt.figure(figsize=(12, 4))
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy')
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Loss')
    plt.show()

plot_history(history)


from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import seaborn as sns

y_true = np.argmax(test_labels, axis=1)
predictions = model.predict(test_dataset)
y_pred = np.argmax(predictions, axis=1)

# Classification Report
class_names = classes
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))


# In[8]:


# Confusion Matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


# In[25]:


"""# Testing"""

from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt

# Testing on a Single Image
test_image_path = r'Alzheimer_s Dataset/test/MildDemented/26 (20).jpg'
test_image = preprocess_image(test_image_path)
test_image = tf.expand_dims(test_image, axis=0)  # Adding batch dimension

prediction = model.predict(test_image)
predicted_class = label_binarizer.inverse_transform(prediction)[0]
print(f"Predicted Class: {predicted_class}")

if predicted_class==0:
    pred_label="MildDemented"
elif predicted_class==1:
    pred_label="ModerateDemented"
elif predicted_class==2:
    pred_label="NonDemented"
else:
    pred_label="Very Mild Demented"

# Display Image + Prediction
plt.imshow(plt.imread(test_image_path))
plt.title(f"Predicted Class: {predicted_class}, Predicted Label: {pred_label}")
plt.axis('off')
plt.show()



# In[ ]:




