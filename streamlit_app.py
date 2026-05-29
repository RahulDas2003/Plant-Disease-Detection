import streamlit as st
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
import os

# Load trained model
model = load_model('saved_model/model.h5')

# Try loading class names from 'data/train' or fallback to 'data/test'
if os.path.exists('data/train'):
    class_folder = 'data/train'
elif os.path.exists('data/test'):
    class_folder = 'data/test'
else:
    st.error("❌ No class folders found in 'data/train' or 'data/test'")
    st.stop()

# Extract class names (folder names)
class_names = sorted(os.listdir(class_folder))

st.title("🌿 Plant Disease Detector")
st.markdown("Upload a leaf image to identify its disease (or health status).")

uploaded = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = image.load_img(uploaded, target_size=(128, 128))
    st.image(img, caption="Uploaded Image", use_column_width=True)
    
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)

    predicted_class = class_names[class_index]
    confidence = prediction[0][class_index] * 100

    st.success(f"🩺 Predicted Class: **{predicted_class}**")
    st.write(f"📊 Confidence: `{confidence:.2f}%`")
