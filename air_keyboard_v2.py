
import cv2
import pyautogui
import mediapipe as mp
import math

# =====================================
# 1. INITIALIZATION
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =====================================
# 2. KEYBOARD LAYOUT
# =====================================

rows = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM")
]


def create_keyboard(frame):

    h, w, _ = frame.shape
    keys = []

    key_width = 85
    key_height = 65
    gap = 10
    start_y = int(h * 0.42)

    for r, row in enumerate(rows):

        total_width = len(row) * (key_width + gap) - gap
        start_x = (w - total_width) // 2

        for c, letter in enumerate(row):

            x = start_x + c * (key_width + gap)
            y = start_y + r * 80

            keys.append(
                (x, y, key_width, key_height, letter)
            )

    keys.append(
        (int(w * 0.30), start_y + 250, 300, 65, "SPACE")
    )

    keys.append(
        (int(w * 0.55), start_y + 250, 260, 65, "BACKSPACE")
    )

    return keys


# =====================================
# 3. FIND KEY
# =====================================

def find_key(x, y, keys):

    for kx, ky, kw, kh, letter in keys:

        if (
            kx <= x <= kx + kw
            and ky <= y <= ky + kh
        ):
            return letter

    return None


# =====================================
# 4. PINCH DETECTION
# =====================================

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


# =====================================
# 5. FINGER BENDING DETECTION
# =====================================

def calculate_angle(a, b, c):

    v1 = (
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    )

    v2 = (
        c.x - b.x,
        c.y - b.y,
        c.z - b.z
    )

    dot_product = sum(
        v1[i] * v2[i] for i in range(3)
    )

    magnitude1 = math.sqrt(
        sum(value ** 2 for value in v1)
    )

    magnitude2 = math.sqrt(
        sum(value ** 2 for value in v2)
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 180

    cosine = dot_product / (magnitude1 * magnitude2)

    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


def is_index_bent(landmarks):

    mcp = landmarks[5]
    pip = landmarks[6]
    tip = landmarks[8]

    angle = calculate_angle(mcp, pip, tip)

    return angle < 150, angle


# =====================================
# 6. TYPE KEY
# =====================================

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


# =====================================
# 7. FINGER LANDMARKS
# =====================================

finger_tips = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20
}


# =====================================
# 8. CAMERA INITIALIZATION
# =====================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():

    print("Camera not detected!")
    hands.close()
    raise SystemExit


window_name = "AIR KEYBOARD V2"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1100, 650)


# =====================================
# 9. GESTURE STATES
# =====================================

previous_pinch = {
    "Left": False,
    "Right": False
}

# Left index bending states
previous_index_bent = False
left_target_key = None

print("AIR KEYBOARD STARTED!")
print("LEFT HAND: Point straight and bend to type.")
print("RIGHT HAND: Point and pinch to type.")
print("Press Q to quit.")


# =====================================
# 10. MAIN LOOP
# =====================================

while cap.isOpened():

    success, frame = cap.read()

    if not success or frame is None:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    keys = create_keyboard(frame)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    selected_keys = {
        "Left": None,
        "Right": None
    }

    detected_hands = set()

    # =================================
    # 11. DETECT BOTH HANDS
    # =================================

    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_label = results.multi_handedness[
                i
            ].classification[0].label

            detected_hands.add(hand_label)

            landmarks = hand_landmarks.landmark

            # --------------------------------
            # DISPLAY FIVE FINGERS
            # --------------------------------

            for finger_name, landmark_id in finger_tips.items():

                finger = landmarks[landmark_id]

                fx = int(finger.x * frame.shape[1])
                fy = int(finger.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (fx, fy),
                    8,
                    (255, 200, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    finger_name,
                    (fx + 10, fy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

            # --------------------------------
            # INDEX FINGER POSITION
            # --------------------------------

            tip = landmarks[8]

            x = int(tip.x * frame.shape[1])
            y = int(tip.y * frame.shape[0])

            cv2.circle(
                frame,
                (x, y),
                15,
                (0, 0, 255),
                -1
            )

            current_key = find_key(x, y, keys)

            selected_keys[hand_label] = current_key

            # --------------------------------
            # DISPLAY HAND NAME
            # --------------------------------

            cv2.putText(
                frame,
                hand_label + " HAND",
                (x + 20, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # =================================
            # LEFT HAND: BEND TO TYPE
            # =================================

            if hand_label == "Left":

                bent, angle = is_index_bent(landmarks)

                # Remember key while finger is straight
                if not bent:

                    if current_key is not None:
                        left_target_key = current_key

                # Type the remembered key on bending
                if bent and not previous_index_bent:

                    if left_target_key is not None:
                        type_key(left_target_key)

                previous_index_bent = bent

                # Display status
                if bent:

                    status = "LEFT INDEX: BENT"
                    color = (0, 255, 0)

                else:

                    status = "LEFT INDEX: STRAIGHT"
                    color = (255, 255, 255)

                cv2.putText(
                    frame,
                    status,
                    (30, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    "Locked key: " + str(left_target_key),
                    (30, 235),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (230, 190, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Finger angle: " + str(int(angle)),
                    (30, 270),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (230, 190, 255),
                    2
                )

            # =================================
            # RIGHT HAND: PINCH TO TYPE
            # =================================

            else:

                current_pinch = detect_pinch(landmarks)

                if (
                    current_pinch
                    and not previous_pinch[hand_label]
                ):

                    if current_key is not None:
                        type_key(current_key)

                previous_pinch[hand_label] = current_pinch

    # =================================
    # 12. RESET WHEN HAND DISAPPEARS
    # =================================

    if "Left" not in detected_hands:

        previous_index_bent = False
        left_target_key = None

    if "Right" not in detected_hands:

        previous_pinch["Right"] = False

    # =================================
    # 13. DRAW PURPLE KEYBOARD
    # =================================

    for x, y, w, h, letter in keys:

        background_color = (75, 35, 85)
        border_color = (210, 170, 255)

        # Highlight selected or locked key
        if (
            letter in selected_keys.values()
            or (
                left_target_key is not None
                and letter == left_target_key
            )
        ):

            background_color = (180, 50, 180)
            border_color = (255, 100, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            background_color,
            -1
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            border_color,
            3
        )

        font_scale = 1.0 if len(letter) == 1 else 0.75

        text_size = cv2.getTextSize(
            letter,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            2
        )[0]

        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2

        cv2.putText(
            frame,
            letter,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2
        )

    # =================================
    # 14. DISPLAY TYPED TEXT
    # =================================

    cv2.putText(
        frame,
        "Typed: " + typed_text[-30:],
        (30, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (230, 190, 255),
        2
    )

    cv2.putText(
        frame,
        "AIR KEYBOARD - TWO HAND MODE",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (210, 170, 255),
        2
    )

    cv2.putText(
        frame,
        "Hands detected: " + str(len(detected_hands)),
        (30, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # =================================
    # 15. DISPLAY CAMERA
    # =================================

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =====================================
# 16. RELEASE RESOURCES
# =====================================

cap.release()
hands.close()
cv2.destroyAllWindows()

print("AIR KEYBOARD STOPPED!")
