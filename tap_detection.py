
import cv2
import mediapipe as mp
import time

# MediaPipe Hand Landmarker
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

# Finger tip landmark IDs
fingers = {
    4: "Thumb",
    8: "Index",
    12: "Middle",
    16: "Ring",
    20: "Little"
}

# Hand connections
connections = [
    (0,1), (1,2), (2,3), (3,4),
    (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# Tap detection settings
TAP_THRESHOLD = 0.025
RELEASE_THRESHOLD = 0.012

# Each finger gets its own detection state
finger_states = {}

tap_count = 0

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

print("Air Tap Detection Started!")
print("Bend a finger down to create a tap.")
print("Press Q in the camera window to quit.")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam")
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        detected_taps = []

        if result.hand_landmarks:

            for hand_index, hand in enumerate(
                result.hand_landmarks
            ):

                hand_label = (
                    result.handedness[hand_index][0].category_name
                )

                points = []

                for landmark in hand:

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    points.append((x, y))

                    cv2.circle(
                        frame, (x, y), 4,
                        (0, 255, 0), -1
                    )

                # Draw hand connections
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

                # Detect each finger independently
                for tip_id, finger_name in fingers.items():

                    x, y = points[tip_id]

                    key = (hand_label, finger_name)

                    current_y = hand[tip_id].y

                    # First time initialization
                    if key not in finger_states:

                        finger_states[key] = {
                            "mode": "ready",
                            "rest_y": current_y,
                            "tap_y": current_y
                        }

                    state = finger_states[key]

                    if state["mode"] == "ready":

                        # Slowly adjust resting position
                        state["rest_y"] = (
                            0.95 * state["rest_y"]
                            + 0.05 * current_y
                        )

                        # Detect downward finger movement
                        if (
                            current_y - state["rest_y"]
                            > TAP_THRESHOLD
                        ):

                            tap_count += 1

                            detected_taps.append(
                                hand_label + "-" + finger_name
                            )

                            state["mode"] = "pressed"
                            state["tap_y"] = current_y

                    else:

                        # Wait for finger to return upward
                        if (
                            state["tap_y"] - current_y
                            > RELEASE_THRESHOLD
                        ):

                            state["mode"] = "ready"
                            state["rest_y"] = current_y

                    # Display fingertip
                    cv2.circle(
                        frame,
                        (x, y),
                        9,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        finger_name,
                        (x - 30, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1
                    )

                    # Highlight detected tap
                    if key in [
                        (name.split("-")[0], name.split("-")[1])
                        for name in detected_taps
                    ]:

                        cv2.putText(
                            frame,
                            "TAP!",
                            (x, y - 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 255),
                            2
                        )

        # Display information
        cv2.putText(
            frame,
            "AIR KEYBOARD - TAP TEST",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Total Taps: " + str(tap_count),
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        if detected_taps:

            print("Tap detected:", ", ".join(detected_taps))

        cv2.imshow("AIR KEYBOARD - TAP DETECTION", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
