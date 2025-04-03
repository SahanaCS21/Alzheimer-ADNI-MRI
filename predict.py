import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import os

# Define Constants
IMG_HEIGHT, IMG_WIDTH = 224, 224
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
MODEL_PATH = "Final_alzheimers_detection_model.h5"

# Load the trained model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found!")

model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    """Preprocesses the image for model prediction."""
    image = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    image = img_to_array(image) / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image


def predict_image(image_path):
    """Loads and predicts a single image."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file '{image_path}' not found!")

    image = preprocess_image(image_path)
    prediction = model.predict(image)
    predicted_class = np.argmax(prediction)
    pred_label = CLASSES[predicted_class]
    confidence = prediction[0][predicted_class] * 100

    # Display results
    plt.imshow(plt.imread(image_path))
    plt.title(f"Predicted: {pred_label} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()

    return pred_label, confidence


if __name__ == "__main__":
    # Example: Provide an image path for prediction
    test_image_path = "Alzheimer_s Dataset/train/VeryMildDemented/verymildDem0.jpg"  # Change this path
    predicted_label, confidence_score = predict_image(test_image_path)
    print(f"Predicted Class: {predicted_label} with Confidence: {confidence_score:.2f}%")


