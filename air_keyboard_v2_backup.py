
import cv2
import pyautogui
import mediapipe as mp
import math

# 1. INITIALIZATION
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 2. KEYBOARD LAYOUT
rows = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM")
]

def create_keyboard(frame):
    h, w, _ = frame.shape
    keys = []

    key_width = 48
    key_height = 42
    gap = 5
    start_y = 170

    for r, row in enumerate(rows):
        total_width = len(row) * (key_width + gap) - gap
        start_x = (w - total_width) // 2

        for c, letter in enumerate(row):
            x = start_x + c * (key_width + gap)
            y = start_y + r * 50
            keys.append((x, y, key_width, key_height, letter))

    keys.append((180, 325, 230, 42, "SPACE"))
    keys.append((430, 325, 150, 42, "BACKSPACE"))

    return keys

# 3. FIND SELECTED KEY
def find_key(x, y, keys):
    for kx, ky, kw, kh, letter in keys:
        if kx <= x <= kx + kw and ky <= y <= ky + kh:
            return letter
    return None

# 4. PINCH DETECTION
def detect_pinch(landmarks):
    thumb = landmarks[4]
    index = landmarks[8]
    wrist = landmarks[0]
    middle_base = landmarks[9]

    distance = math.sqrt(
        (thumb.x - index.x) ** 2 +
        (thumb.y - index.y) ** 2
    )

    palm_size = math.sqrt(
        (wrist.x - middle_base.x) ** 2 +
        (wrist.y - middle_base.y) ** 2
    )

    if palm_size == 0:
        return False

    return distance < palm_size * 0.35

# 5. TYPED TEXT
typed_text = ""


def type_key(key):

    global typed_text

    if key == "SPACE":
        typed_text += " "
        pyautogui.press("space")

    elif key == "BACKSPACE":
        typed_text = typed_text[:-1]
        pyautogui.press("backspace")

    elif key is not None:
        typed_text += key
        pyautogui.write(key)

    print("Typed:", key)


# 6. CAMERA INITIALIZATION
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not detected!")
    hands.close()
    raise SystemExit

previous_pinch = {
    "Left": False,
    "Right": False
}

print("AIR KEYBOARD STARTED!")
print("Point at a key and pinch to type.")
print("Press Q to quit.")

# 7. MAIN LOOP
while cap.isOpened():

    success, frame = cap.read()

    if not success or frame is None:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    keys = create_keyboard(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    selected_key = None

    # 8. HAND DETECTION
    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_label = results.multi_handedness[i].classification[0].label
            landmarks = hand_landmarks.landmark

            tip = landmarks[8]

            x = int(tip.x * frame.shape[1])
            y = int(tip.y * frame.shape[0])

            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            current_key = find_key(x, y, keys)

            if current_key is not None:
                selected_key = current_key

            current_pinch = detect_pinch(landmarks)

            if current_pinch and not previous_pinch[hand_label]:
                if current_key is not None:
                    type_key(current_key)

            previous_pinch[hand_label] = current_pinch

    # 9. DISPLAY PURPLE KEYBOARD
    for x, y, w, h, letter in keys:

        background_color = (75, 35, 85)
        border_color = (210, 170, 255)
        text_color = (255, 255, 255)

        if letter == selected_key:
            background_color = (180, 50, 180)
            border_color = (255, 100, 255)

        cv2.rectangle(
            frame, (x, y), (x + w, y + h),
            background_color, -1
        )

        cv2.rectangle(
            frame, (x, y), (x + w, y + h),
            border_color, 2
        )

        cv2.putText(
            frame, letter, (x + 5, y + 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            text_color, 2
        )

    # 10. DISPLAY TYPED TEXT
    cv2.putText(
        frame, "Typed: " + typed_text[-25:],
        (15, 50), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (230, 190, 255), 2
    )

    cv2.putText(
        frame, "AIR KEYBOARD",
        (15, 90), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (210, 170, 255), 2
    )

    # 11. SHOW CAMERA WINDOW
    cv2.imshow("AIR KEYBOARD V2", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 12. RELEASE RESOURCES
cap.release()
hands.close()
cv2.destroyAllWindows()

print("AIR KEYBOARD STOPPED!")
