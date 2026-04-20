import cv2
import numpy as np

def preprocess_face(face_img):
    # Resize to model input size
    face = cv2.resize(face_img, (64, 64))  
    
    # Normalize pixel values
    face = face.astype("float32") / 255.0  
    
    # Add channel dimension (grayscale → 1 channel)
    face = np.expand_dims(face, axis=-1)  
    
    # Add batch dimension
    face = np.expand_dims(face, axis=0)  
    
    return face