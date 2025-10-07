# # # Import Libraries
# # import os
# # import glob
# # import matplotlib.pyplot as plt
# # from sklearn.model_selection import train_test_split
# # from PIL import Image
# # import numpy as np
# #
# # # Define Paths
# # dataset_dir = "Alzheimer_s Dataset/train"  # Root folder containing class folders
# #
# # # Adjust class names to match actual folder names
# # classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
# #
# # # Load Data with Correct Folder Names
# # image_paths, labels = [], []
# #
# # for class_label, class_name in enumerate(classes):
# #     class_dir = os.path.join(dataset_dir, class_name)
# #
# #     # Check if the folder exists
# #     if not os.path.exists(class_dir):
# #         print(f"Error: Folder {class_dir} does not exist.")
# #         continue
# #
# #     # Support multiple image formats
# #     image_extensions = ['jpg', 'jpeg', 'png']
# #     files = []
# #     for ext in image_extensions:
# #         files.extend(glob.glob(f"{class_dir}/*.{ext}"))
# #
# #     # Debug: Print number of files found per class
# #     print(f"Class: {class_name}, Files Found: {len(files)}")
# #
# #     # Append file paths and labels
# #     for file_path in files:
# #         image_paths.append(file_path)
# #         labels.append(class_label)
# #
# # # Check if images are loaded
# # if len(image_paths) == 0:
# #     raise ValueError("No images found. Check dataset folder names or file paths.")
# #
# # # Split Dataset
# # train_paths, test_paths, train_labels, test_labels = train_test_split(
# #     image_paths, labels, test_size=0.2, random_state=42, stratify=labels
# # )
# #
# # # Debugging: Print dataset sizes
# # print(f"Total images: {len(image_paths)}")
# # print(f"Training images: {len(train_paths)}, Testing images: {len(test_paths)}")
# #
# # import tensorflow as tf
# # from tensorflow.keras.preprocessing.image import ImageDataGenerator
# # from sklearn.preprocessing import LabelBinarizer
# #
# # # Normalize image paths and labels
# # train_paths = np.array(train_paths)
# # test_paths = np.array(test_paths)
# #
# # # One-hot encode the labels
# # label_binarizer = LabelBinarizer()
# # train_labels = label_binarizer.fit_transform(train_labels)
# # test_labels = label_binarizer.transform(test_labels)
# #
# # # Preprocessing Function for Images
# # IMG_HEIGHT, IMG_WIDTH = 299, 299
# #
# # def preprocess_image(image_path):
# #     image = tf.io.read_file(image_path)
# #     image = tf.image.decode_jpeg(image, channels=3)
# #     image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
# #     image = image / 255.0  # Normalize to [0, 1]
# #     return image
# #
# # # Load Dataset
# # def load_dataset(image_paths, labels):
# #     dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
# #     dataset = dataset.map(lambda x, y: (preprocess_image(x), y))
# #     return dataset
# #
# # # Prepare Train and Test Datasets
# # train_dataset = load_dataset(train_paths, train_labels)
# # test_dataset = load_dataset(test_paths, test_labels)
# #
# # # Batch and Shuffle the Datasets
# # BATCH_SIZE = 32
# # train_dataset = train_dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
# # test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
# #
# # """# Model Training"""
# # from inceptionv4 import inception_v4
# # from tensorflow.keras import layers, models
# # import tensorflow as tf
# #
# #
# # import tensorflow as tf
# # from tensorflow.keras import layers, models
# #
# # def build_model():
# #     # Load InceptionV4 model as a base (without the top layers)
# #     base_model = inception_v4(num_classes=4, dropout_keep_prob=0.2, weights="imagenet", include_top=False)
# #
# #     # Freeze the layers of InceptionV4 (useful for transfer learning)
# #     base_model.trainable = False
# #
# #     # Add custom layers for classification
# #     x = base_model.output
# #     x = layers.GlobalAveragePooling2D()(x)  # Flatten feature maps
# #     x = layers.Dense(128, activation='relu')(x)
# #     x = layers.Dropout(0.5)(x)
# #     predictions = layers.Dense(4, activation='softmax')(x)  # Ensure num_classes=4
# #
# #     # Create final model
# #     model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
# #
# #     return model
# #
# #
# # model = build_model()
# #
# #
# # from tensorflow.keras.optimizers import Adam
# #
# # # Compile the Model
# # model.compile(optimizer=Adam(learning_rate=0.0001),
# #               loss='categorical_crossentropy',
# #               metrics=['accuracy'])
# # model.summary()
# # # Train the Model
# # EPOCHS = 15
# # history = model.fit(
# #     train_dataset,
# #     validation_data=test_dataset,
# #     epochs=EPOCHS
# # )
# #
# # # Save the Model
# # model.save("alzheimers_detection_model.h5")
# # # from tensorflow.keras.applications import InceptionV3
# # # from tensorflow.keras import layers, models
# # # import tensorflow as tf
# # #
# # # def build_model():
# # #     # Load InceptionV3 model as a base (without the top layers)
# # #     base_model = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
# # #
# # #     # Freeze the layers of InceptionV3 (to prevent retraining)
# # #     base_model.trainable = False
# # #     model = models.Sequential([
# # #         base_model,
# # #         layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
# # #         layers.MaxPooling2D((2, 2)),
# # #         layers.Conv2D(64, (3, 3), activation='relu'),
# # #         layers.MaxPooling2D((2, 2)),
# # #         layers.Conv2D(128, (3, 3), activation='relu'),
# # #         layers.MaxPooling2D((2, 2)),
# # #         layers.Flatten(),
# # #         layers.Dense(128, activation='relu'),
# # #         layers.Dropout(0.5),
# # #         layers.Dense(len(classes), activation='softmax')  # Number of classes
# # #     ])
# # #     return model
# # #
# # # model = build_model()
# # # model.summary()
# # #
# # # from tensorflow.keras.optimizers import Adam
# # #
# # # # Compile the Model
# # # model.compile(optimizer=Adam(learning_rate=0.0001),
# # #               loss='categorical_crossentropy',
# # #               metrics=['accuracy'])
# # #
# # # # Train the Model
# # # EPOCHS = 30
# # # history = model.fit(
# # #     train_dataset,
# # #     validation_data=test_dataset,
# # #     epochs=EPOCHS
# # # )
# # #
# # # # Save the Model
# # # model.save("alzheimers_detection_model.h5")
# #
# # """# Evaluation"""
# #
# # # Plot Accuracy and Loss
# # import matplotlib.pyplot as plt
# #
# # loss, accuracy = model.evaluate(test_dataset)
# # print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
# #
# # def plot_history(history):
# #     plt.figure(figsize=(12, 4))
# #     # Accuracy Plot
# #     plt.subplot(1, 2, 1)
# #     plt.plot(history.history['accuracy'], label='Training Accuracy')
# #     plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
# #     plt.legend()
# #     plt.title('Accuracy')
# #     # Loss Plot
# #     plt.subplot(1, 2, 2)
# #     plt.plot(history.history['loss'], label='Training Loss')
# #     plt.plot(history.history['val_loss'], label='Validation Loss')
# #     plt.legend()
# #     plt.title('Loss')
# #     plt.show()
# #
# # plot_history(history)
# #
# # from sklearn.metrics import classification_report, confusion_matrix
# # import numpy as np
# # import seaborn as sns
# #
# # y_true = np.argmax(test_labels, axis=1)
# # predictions = model.predict(test_dataset)
# # y_pred = np.argmax(predictions, axis=1)
# #
# # # Classification Report
# # class_names = classes
# # print("Classification Report:")
# # print(classification_report(y_true, y_pred, target_names=class_names))
# #
# # # Confusion Matrix
# # plt.figure(figsize=(10, 8))
# # cm = confusion_matrix(y_true, y_pred)
# # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
# # plt.title('Confusion Matrix')
# # plt.xlabel('Predicted')
# # plt.ylabel('True')
# # plt.show()
# #
# # """# Testing"""
# #
# # from tensorflow.keras.models import load_model
# # import numpy as np
# # import matplotlib.pyplot as plt
# #
# # # Testing on a Single Image
# # test_image_path = r'Alzheimer_s Dataset/test/MildDemented/26.jpg'
# # test_image = preprocess_image(test_image_path)
# # test_image = tf.expand_dims(test_image, axis=0)  # Adding batch dimension
# #
# # prediction = model.predict(test_image)
# # predicted_class = label_binarizer.inverse_transform(prediction)[0]
# # print(f"Predicted Class: {predicted_class}")
# #
# # if predicted_class==0:
# #     pred_label="Mild Dementia"
# # elif predicted_class==1:
# #     pred_label="Moderate Dementia"
# # elif predicted_class==2:
# #     pred_label="Non Demented"
# # else:
# #     pred_label="Very Mild Dementia"
# #
# # # Display Image + Prediction
# # plt.imshow(plt.imread(test_image_path))
# # plt.title(f"Predicted Class: {predicted_class}, Predicted Label: {pred_label}")
# # plt.axis('off')
# # plt.show()
# #
# #
# # Import Libraries
# import os
# import glob
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from PIL import Image
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras import layers, models
# from sklearn.preprocessing import LabelBinarizer
# from inceptionv4 import inception_v4  # Ensure inceptionv4.py is in the same directory
# import tensorflow as tf
# tf.keras.backend.set_image_data_format('channels_last')
#
# # Define Paths
# dataset_dir = "Alzheimer_s Dataset/train"
#
# # Define Classes
# classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
#
# # Load Data
# image_paths, labels = [], []
# for class_label, class_name in enumerate(classes):
#     class_dir = os.path.join(dataset_dir, class_name)
#     if not os.path.exists(class_dir):
#         print(f"Error: Folder {class_dir} does not exist.")
#         continue
#
#     # Support multiple image formats
#     image_extensions = ['jpg', 'jpeg', 'png']
#     files = []
#     for ext in image_extensions:
#         files.extend(glob.glob(f"{class_dir}/*.{ext}"))
#
#     print(f"Class: {class_name}, Files Found: {len(files)}")
#
#     for file_path in files:
#         image_paths.append(file_path)
#         labels.append(class_label)
#
# if len(image_paths) == 0:
#     raise ValueError("No images found. Check dataset folder names or file paths.")
#
# # Split Dataset
# train_paths, test_paths, train_labels, test_labels = train_test_split(
#     image_paths, labels, test_size=0.2, random_state=42, stratify=labels
# )
#
# # Normalize image paths and labels
# train_paths = np.array(train_paths)
# test_paths = np.array(test_paths)
#
# # One-hot encode the labels
# label_binarizer = LabelBinarizer()
# train_labels = label_binarizer.fit_transform(train_labels)
# test_labels = label_binarizer.transform(test_labels)
#
# # Preprocessing Function
# IMG_HEIGHT, IMG_WIDTH = 299, 299
#
# def preprocess_image(image_path):
#     image = tf.io.read_file(image_path)
#     image = tf.image.decode_jpeg(image, channels=3)
#     image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
#     image = image / 255.0  # Normalize to [0, 1]
#     return image
#
# # Load Dataset
# def load_dataset(image_paths, labels):
#     dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
#     dataset = dataset.map(lambda x, y: (preprocess_image(x), y))
#     return dataset
#
# # Prepare Train and Test Datasets
# BATCH_SIZE = 32
# train_dataset = load_dataset(train_paths, train_labels).shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
# test_dataset = load_dataset(test_paths, test_labels).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
#
# # Model Building
# def build_model():
#     base_model = inception_v4(num_classes=4, dropout_keep_prob=0.2, weights="imagenet", include_top=False)
#     base_model.trainable = False  # Freeze layers
#
#     x = base_model.output
#     x = layers.GlobalAveragePooling2D()(x)
#     x = layers.Dense(128, activation='relu')(x)
#     x = layers.Dropout(0.5)(x)
#     predictions = layers.Dense(4, activation='softmax')(x)
#
#     model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
#     return model
#
# # Compile Model
# model = build_model()
# model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
#
# # Train Model
# EPOCHS = 15
# history = model.fit(train_dataset, validation_data=test_dataset, epochs=EPOCHS)
#
# # Save Model
# model.save("alzheimers_detection_model.h5")
#
# # Evaluation
# loss, accuracy = model.evaluate(test_dataset)
# print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
#
# # Plot Accuracy & Loss
# def plot_history(history):
#     plt.figure(figsize=(12, 4))
#     plt.subplot(1, 2, 1)
#     plt.plot(history.history['accuracy'], label='Training Accuracy')
#     plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
#     plt.legend()
#     plt.title('Accuracy')
#
#     plt.subplot(1, 2, 2)
#     plt.plot(history.history['loss'], label='Training Loss')
#     plt.plot(history.history['val_loss'], label='Validation Loss')
#     plt.legend()
#     plt.title('Loss')
#     plt.show()
#
# plot_history(history)
#
# # Classification Report & Confusion Matrix
# from sklearn.metrics import classification_report, confusion_matrix
# import seaborn as sns
#
# y_true = np.argmax(test_labels, axis=1)
# predictions = model.predict(test_dataset)
# y_pred = np.argmax(predictions, axis=1)
#
# print("Classification Report:")
# print(classification_report(y_true, y_pred, target_names=classes))
#
# plt.figure(figsize=(10, 8))
# cm = confusion_matrix(y_true, y_pred)
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
# plt.title('Confusion Matrix')
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.show()
#
# # Testing on a Single Image
# test_image_path = r'Alzheimer_s Dataset/test/MildDemented/26.jpg'
# test_image = preprocess_image(test_image_path)
# test_image = tf.expand_dims(test_image, axis=0)
#
# prediction = model.predict(test_image)
# predicted_class = np.argmax(prediction)
#
# # Map Prediction to Label
# pred_label = classes[predicted_class]
# print(f"Predicted Class: {pred_label}")
#
# # Display Image & Prediction
# plt.imshow(plt.imread(test_image_path))
# plt.title(f"Predicted Class: {pred_label}")
# plt.axis('off')
# plt.show()
# Import Libraries
import os
import glob
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np

# # Define Paths
# dataset_dir = "Alzheimer_s Dataset/train"  # Root folder containing class folders
#
# # Adjust class names to match actual folder names
# classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]

# # Load Data with Correct Folder Names
# image_paths, labels = [], []
#
# for class_label, class_name in enumerate(classes):
#     class_dir = os.path.join(dataset_dir, class_name)
#
#     # Check if the folder exists
#     if not os.path.exists(class_dir):
#         print(f"Error: Folder {class_dir} does not exist.")
#         continue
#
#     # Support multiple image formats
#     image_extensions = ['jpg', 'jpeg', 'png']
#     files = []
#     for ext in image_extensions:
#         files.extend(glob.glob(f"{class_dir}/*.{ext}"))
#
#     # Debug: Print number of files found per class
#     print(f"Class: {class_name}, Files Found: {len(files)}")
#
#     # Append file paths and labels
#     for file_path in files:
#         image_paths.append(file_path)
#         labels.append(class_label)
#
# # Check if images are loaded
# if len(image_paths) == 0:
#     raise ValueError("No images found. Check dataset folder names or file paths.")
#
# # Split Dataset
# train_paths, test_paths, train_labels, test_labels = train_test_split(
#     image_paths, labels, test_size=0.2, random_state=42, stratify=labels
# )
#
# # Debugging: Print dataset sizes
# print(f"Total images: {len(image_paths)}")
# print(f"Training images: {len(train_paths)}, Testing images: {len(test_paths)}")
#
# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from sklearn.preprocessing import LabelBinarizer
#
# # Normalize image paths and labels
# train_paths = np.array(train_paths)
# test_paths = np.array(test_paths)
#
# # One-hot encode the labels
# label_binarizer = LabelBinarizer()
# train_labels = label_binarizer.fit_transform(train_labels)
# test_labels = label_binarizer.transform(test_labels)
#
# # Preprocessing Function for Images
# IMG_HEIGHT, IMG_WIDTH = 224, 224
#
# def preprocess_image(image_path):
#     image = tf.io.read_file(image_path)
#     image = tf.image.decode_jpeg(image, channels=3)
#     image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
#     image = image / 255.0  # Normalize to [0, 1]
#     return image
#
# # Load Dataset
# def load_dataset(image_paths, labels):
#     dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
#     dataset = dataset.map(lambda x, y: (preprocess_image(x), y))
#     return dataset
#
# # Prepare Train and Test Datasets
# train_dataset = load_dataset(train_paths, train_labels)
# test_dataset = load_dataset(test_paths, test_labels)
#
# # Batch and Shuffle the Datasets
# BATCH_SIZE = 32
# train_dataset = train_dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
# test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
#
# """# Model Training"""
#
# from tensorflow.keras import layers, models
#
# def build_model():
#     model = models.Sequential([
#         layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
#         layers.MaxPooling2D((2, 2)),
#         layers.Conv2D(64, (3, 3), activation='relu'),
#         layers.MaxPooling2D((2, 2)),
#         layers.Conv2D(128, (3, 3), activation='relu'),
#         layers.MaxPooling2D((2, 2)),
#         layers.Flatten(),
#         layers.Dense(128, activation='relu'),
#         layers.Dropout(0.5),
#         layers.Dense(len(classes), activation='softmax')  # Number of classes
#     ])
#     return model
#
# model = build_model()
# model.summary()
#
# from tensorflow.keras.optimizers import Adam
#
# # Compile the Model
# model.compile(optimizer=Adam(learning_rate=0.0001),
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])
#
# # Train the Model
# EPOCHS = 30
# history = model.fit(
#     train_dataset,
#     validation_data=test_dataset,
#     epochs=EPOCHS
# )
#
# # Save the Model
# model.save("alzheimers_detection_model.h5")
#
# """# Evaluation"""
#
# # Plot Accuracy and Loss
# import matplotlib.pyplot as plt
#
# loss, accuracy = model.evaluate(test_dataset)
# print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
#
# def plot_history(history):
#     plt.figure(figsize=(12, 4))
#     # Accuracy Plot
#     plt.subplot(1, 2, 1)
#     plt.plot(history.history['accuracy'], label='Training Accuracy')
#     plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
#     plt.legend()
#     plt.title('Accuracy')
#     # Loss Plot
#     plt.subplot(1, 2, 2)
#     plt.plot(history.history['loss'], label='Training Loss')
#     plt.plot(history.history['val_loss'], label='Validation Loss')
#     plt.legend()
#     plt.title('Loss')
#     plt.show()
#
# plot_history(history)
#
# from sklearn.metrics import classification_report, confusion_matrix
# import numpy as np
# import seaborn as sns
#
# y_true = np.argmax(test_labels, axis=1)
# predictions = model.predict(test_dataset)
# y_pred = np.argmax(predictions, axis=1)
#
# # Classification Report
# class_names = classes
# print("Classification Report:")
# print(classification_report(y_true, y_pred, target_names=class_names))
#
# # Confusion Matrix
# plt.figure(figsize=(10, 8))
# cm = confusion_matrix(y_true, y_pred)
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
# plt.title('Confusion Matrix')
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.show()
#
# """# Testing"""
#
# from tensorflow.keras.models import load_model
# import numpy as np
# import matplotlib.pyplot as plt
#
# # Testing on a Single Image
# test_image_path = r'Alzheimer_s Dataset/test/MildDemented/26.jpg'
# test_image = preprocess_image(test_image_path)
# test_image = tf.expand_dims(test_image, axis=0)  # Adding batch dimension
#
# prediction = model.predict(test_image)
# predicted_class = label_binarizer.inverse_transform(prediction)[0]
# print(f"Predicted Class: {predicted_class}")
#
# if predicted_class==0:
#     pred_label="Mild Dementia"
# elif predicted_class==1:
#     pred_label="Moderate Dementia"
# elif predicted_class==2:
#     pred_label="Non Demented"
# else:
#     pred_label="Very Mild Dementia"
#
# # Display Image + Prediction
# plt.imshow(plt.imread(test_image_path))
# plt.title(f"Predicted Class: {predicted_class}, Predicted Label: {pred_label}")
# plt.axis('off')
# plt.show()

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from inceptionv4 import inception_v4, preprocess_input  # Assuming inceptionv4.py is correctly implemented

# Directories
# Define Paths
 # Root folder containing class folders

# Adjust class names to match actual folder names
classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
DATASET_PATH = "Alzheimer_s Dataset/"
TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VAL_DIR = os.path.join(DATASET_PATH, "test")

# Hyperparameters
IMG_SIZE = (299, 299)  # InceptionV4 expects 299x299 images
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
NUM_CLASSES = 4  # Adjust based on dataset

# Data Generators
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Model
base_model = inception_v4(num_classes=4,dropout_keep_prob=0.2,include_top=False, weights='imagenet')

# Fine-tuning: Unfreeze top layers
for layer in base_model.layers:
    layer.trainable = False  # Freeze all layers initially

# Add custom classifier
x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
x = tf.keras.layers.Dense(512, activation='relu')(x)
x = tf.keras.layers.Dropout(0.5)(x)
out = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = tf.keras.Model(inputs=base_model.input, outputs=out)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=LR),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
checkpoint = ModelCheckpoint("best_model.h5", save_best_only=True, monitor='val_loss', mode='min')
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[checkpoint, lr_scheduler, early_stopping]
)

# Save final model
model.save("final_model.h5")

