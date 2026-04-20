import cv2
import numpy as np
import time
from collections import deque
from tensorflow.keras.models import load_model

from utils.preprocess import preprocess_face
from utils.labels import emotion_labels
from utils.detector import load_face_detector, detect_faces

# 🔥 Load model safely
model = load_model('models/emotion_model.hdf5', compile=False)

# Load face detector
face_detector = load_face_detector('haarcascade/haarcascade_frontalface_default.xml')

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Webcam not detected")
    exit()

# 🧠 Stability buffer (fix fluctuation)
emotion_buffer = deque(maxlen=30)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detect_faces(face_detector, gray)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            processed_face = preprocess_face(face)

            # 🔥 prediction
            prediction = model.predict(processed_face, verbose=0)

            # 🎯 confidence check
            confidence = np.max(prediction)

            if confidence > 0.7:
                label = emotion_labels[np.argmax(prediction)]
            else:
                label = "Uncertain"

            # 🧠 smoothing (stability fix)
            emotion_buffer.append(label)
            label = max(set(emotion_buffer), key=emotion_buffer.count)

        except Exception as e:
            print("Error:", e)
            label = "Unknown"

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Put label
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Expression Detection", frame)

    # ⏱ smooth delay (controls speed + reduces flicker)
    if cv2.waitKey(50) & 0xFF == 27:  # 100ms delay
        break

    time.sleep(0.03)  # extra smoothing

cap.release()
cv2.destroyAllWindows()