
import cv2
import time

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not open!")
    exit()

print("Camera opened. Waiting for video...")

time.sleep(2)

while True:
    ret, frame = cap.read()

    if ret and frame is not None:
        cv2.imshow("CAMERA TEST", frame)
    else:
        print("Frame not received. Retrying...")
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
