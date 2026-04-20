import cv2

def load_face_detector(path):
    return cv2.CascadeClassifier(path)

def detect_faces(detector, gray_img):
    faces = detector.detectMultiScale(gray_img, scaleFactor=1.3, minNeighbors=5)
    return faces