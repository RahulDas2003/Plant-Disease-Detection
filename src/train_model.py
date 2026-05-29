import os
import tensorflow as tf
from preprocess import get_data_generators  # Import preprocessing function

# Assign required Keras classes from TensorFlow
Sequential = tf.keras.models.Sequential
Conv2D = tf.keras.layers.Conv2D
MaxPooling2D = tf.keras.layers.MaxPooling2D
Flatten = tf.keras.layers.Flatten
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout

# Define data directories
train_dir = '../data/train'
test_dir = '../data/test'

# Get preprocessed data generators
train_gen, test_gen = get_data_generators(train_dir, test_dir)

# Define CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_gen.num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(train_gen, validation_data=test_gen, epochs=10)

# Save the trained model
model.save('../saved_model/model.h5')

print("✅ Model training complete and saved to 'saved_model/model.h5'")
