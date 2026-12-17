
import cv2
import mediapipe as mp
import time

# Load MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# Hand connections
connections = [
    (0,1), (1,2), (2,3), (3,4),
    (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# Finger names
finger_names = {
    4: "Thumb",
    8: "Index",
    12: "Middle",
    16: "Ring",
    20: "Little"
}

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Webcam started!")
print("Press Q to quit.")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam frame")
            break

        # Mirror webcam image
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Create MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hands
        timestamp = time.monotonic_ns() // 1_000_000

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        # Draw detected hands
        if result.hand_landmarks:

            for hand_index, hand in enumerate(result.hand_landmarks):

                h, w, _ = frame.shape
                points = []

                # Identify left or right hand
                hand_label = result.handedness[hand_index][0].category_name

                # Get landmark coordinates
                for landmark in hand:

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                # Draw connections
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

                # Display hand name
                wrist_x, wrist_y = points[0]

                cv2.putText(
                    frame,
                    hand_label,
                    (wrist_x, wrist_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                # Identify fingertips
                for tip, name in finger_names.items():

                    x, y = points[tip]

                    cv2.circle(
                        frame,
                        (x, y),
                        9,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        name,
                        (x - 30, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1
                    )

            # Display number of hands
            cv2.putText(
                frame,
                "Hands Detected: " + str(len(result.hand_landmarks)),
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "Show your hands",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # Display webcam
        cv2.imshow(
            "AIR KEYBOARD - Hand Tracking",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release webcam
cap.release()
cv2.destroyAllWindows()
