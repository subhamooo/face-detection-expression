import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
from tensorflow.keras.models import load_model

# ================= CONFIG =================
st.set_page_config(page_title="Emotion AI", layout="wide")

# ================= CUSTOM CSS =================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1f1c2c, #928dab);
}
.main {
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 20px;
}
.glass {
    backdrop-filter: blur(10px);
    background: rgba(255,255,255,0.1);
    border-radius: 15px;
    padding: 15px;
}
h1, h2, h3 {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ================= EMOJI MAP =================
emotion_emoji = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😄",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐"
}

emotion_labels = list(emotion_emoji.keys())

# ================= LOAD MODEL =================
@st.cache_resource
def load_emotion_model():
    return load_model("models/emotion_model.hdf5", compile=False)

model = load_emotion_model()

# ================= FACE DETECTOR =================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ================= PREPROCESS =================
def preprocess_face(face):
    face = cv2.resize(face, (64, 64))
    face = face / 255.0
    face = np.reshape(face, (1, 64, 64, 1))
    return face

# ================= SIDEBAR =================
st.sidebar.title("🎛️ Controls")
run = st.sidebar.checkbox("Start Camera")

# ================= UI =================
st.title("🧠 Real-Time Emotion Detection")

col1, col2 = st.columns([2, 1])
frame_placeholder = col1.empty()
stats_placeholder = col2.empty()

# ================= STATE (IMPORTANT) =================
emotion_history = []

last_prediction_time = 0
current_label = "Neutral"
UPDATE_INTERVAL = 3  # seconds

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

while run:

    ret, frame = cap.read()
    if not ret:
        st.error("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    emotion_count = {label: 0 for label in emotion_labels}

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        try:
            processed = preprocess_face(face)

            # ================= FIX: SLOW PREDICTION =================
            current_time = time.time()

            if current_time - last_prediction_time > UPDATE_INTERVAL:
                prediction = model.predict(processed, verbose=0)
                current_label = emotion_labels[np.argmax(prediction)]
                last_prediction_time = current_time

            label = current_label

            emotion_count[label] += 1
            emotion_history.append(label)

        except Exception as e:
            label = "Unknown"

        # DRAW BOX
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # TEXT (NO emoji in cv2 → avoids weird "?")
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # SHOW FRAME
    frame_placeholder.image(frame, channels="BGR")

    # ================= RIGHT PANEL =================
    with stats_placeholder.container():
        st.markdown("### 🎭 Live Emotions")

        for emo, count in emotion_count.items():
            st.progress(count / (len(faces) + 1), text=f"{emotion_emoji[emo]} {emo}")

    time.sleep(0.03)

cap.release()