
import cv2
import mediapipe as mp
import numpy as np

print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", mp.__version__)
print("NumPy version:", np.__version__)

print("MediaPipe solutions available:", hasattr(mp, "solutions"))

if hasattr(mp, "solutions"):
    print("Hand tracking available:", hasattr(mp.solutions, "hands"))
