# src/evaluate_model.py

import tensorflow as tf
from preprocess import get_data_generators

# Load trained model
model = tf.keras.models.load_model('../saved_model/model.h5')

# Load data generators (we only need the test generator)
_, test_gen = get_data_generators('../data/train', '../data/test')

# Evaluate the model
loss, accuracy = model.evaluate(test_gen)
print(f"✅ Evaluation Complete\nTest Accuracy: {accuracy * 100:.2f}%\nTest Loss: {loss:.4f}")
