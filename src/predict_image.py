# src/predict_image.py

import tensorflow as tf
import numpy as np
import os

# Assign the image loading utilities explicitly from tf
image = tf.keras.preprocessing.image

# Load model
model = tf.keras.models.load_model('../saved_model/model.h5')

# Load class names from train directory
class_names = sorted(os.listdir('../data/train'))

def predict_image(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_label = class_names[predicted_index]
    confidence = predictions[0][predicted_index]

    print(f"✅ Prediction Result")
    print(f"Predicted Class : {predicted_label}")
    print(f"Confidence       : {confidence * 100:.2f}%")

# Example usage
if __name__ == '__main__':
    test_image_path = '../sample_images/test_leaf.jpg'  # Replace with actual path
    predict_image(test_image_path)
