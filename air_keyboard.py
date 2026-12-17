
import cv2
import mediapipe as mp
import math
import time
import pyautogui

# ==========================================
# 1. INITIALIZATION
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================================
# 2. FINGER TO KEY MAPPING
# ==========================================

finger_keys = {
    ("Left", "Little"): "a",
    ("Left", "Ring"): "s",
    ("Left", "Middle"): "d",
    ("Left", "Index"): "f",

    ("Right", "Index"): "j",
    ("Right", "Middle"): "k",
    ("Right", "Ring"): "l",
    ("Right", "Little"): ";",

    ("Left", "Thumb"): "SPACE",
    ("Right", "Thumb"): "SPACE"
}

# ==========================================
# 3. KEYBOARD LAYOUT
# ==========================================

def create_keyboard(frame_width, frame_height):

    keys = []

    rows = [
        ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
        ["A", "S", "D", "F", "G", "H", "J", "K", "L", ";"],
        ["Z", "X", "C", "V", "B", "N", "M"]
    ]

    margin = 15
    gap = 4

    key_width = (
        frame_width - 2 * margin - 9 * gap
    ) // 10

    key_height = 42
    start_y = int(frame_height * 0.52)

    for row_index, row in enumerate(rows):

        y = start_y + row_index * 49

        if row_index == 2:
            total_width = 7 * key_width + 6 * gap
            start_x = (frame_width - total_width) // 2
        else:
            start_x = margin

        for col_index, letter in enumerate(row):

            x = start_x + col_index * (key_width + gap)

            keys.append((
                x, y, key_width, key_height, letter
            ))

    # Space bar
    space_width = int(frame_width * 0.45)
    space_height = 42

    space_x = (frame_width - space_width) // 2
    space_y = start_y + 3 * 49

    keys.append((
        space_x,
        space_y,
        space_width,
        space_height,
        "SPACE"
    ))

    # Backspace key
    backspace_width = 110
    backspace_height = 35

    backspace_x = frame_width - backspace_width - 15
    backspace_y = 15

    keys.append((
        backspace_x,
        backspace_y,
        backspace_width,
        backspace_height,
        "BACKSPACE"
    ))

    return keys


# ==========================================
# 4. FINGER ANGLE DETECTION
# ==========================================

def calculate_angle(a, b, c):

    angle1 = math.atan2(
        a[1] - b[1],
        a[0] - b[0]
    )

    angle2 = math.atan2(
        c[1] - b[1],
        c[0] - b[0]
    )

    angle = abs(math.degrees(angle1 - angle2))

    if angle > 180:
        angle = 360 - angle

    return angle


def is_finger_bent(landmarks, finger):

    finger_points = {
        "Thumb": (2, 3, 4),
        "Index": (5, 6, 8),
        "Middle": (9, 10, 12),
        "Ring": (13, 14, 16),
        "Little": (17, 18, 20)
    }

    a_index, b_index, c_index = finger_points[finger]

    a = landmarks[a_index]
    b = landmarks[b_index]
    c = landmarks[c_index]

    angle = calculate_angle(
        (a.x, a.y),
        (b.x, b.y),
        (c.x, c.y)
    )

    return angle < 145


# ==========================================
# 5. TYPE KEY
# ==========================================

typed_text = ""


def type_key(key):

    global typed_text

    if key == "SPACE":

        typed_text += " "
        pyautogui.press("space")

    elif key == "BACKSPACE":

        typed_text = typed_text[:-1]
        pyautogui.press("backspace")

    else:

        typed_text += key
        pyautogui.write(key)

    print("Typed:", key)


# ==========================================
# 6. CAMERA INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Camera not detected!")
    hands.close()
    raise SystemExit

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

keys = create_keyboard(frame_width, frame_height)


# ==========================================
# 7. FINGER STABILITY TRACKING
# ==========================================

candidate_state = {}
stable_state = {}
state_start_time = {}

debounce_time = 0.12

# Backspace combination tracking
backspace_cooldown = 0.5
last_backspace_time = 0

print("AIR KEYBOARD STARTED!")
print("Bend your fingers to type.")
print("Bend RIGHT INDEX + MIDDLE together for BACKSPACE.")
print("Press Q to quit.")


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb_frame)

    current_time = time.time()

    # Reset current detection for this frame
    detected_hands = {}

    # ======================================
    # 9. DETECT BOTH HANDS
    # ======================================

    if results.multi_hand_landmarks:

        for hand_index, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):

            landmarks = hand_landmarks.landmark

            hand_label = results.multi_handedness[
                hand_index
            ].classification[0].label

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            detected_hands[hand_label] = landmarks

            # ==================================
            # 10. DETECT ALL FIVE FINGERS
            # ==================================

            for finger in [
                "Thumb",
                "Index",
                "Middle",
                "Ring",
                "Little"
            ]:

                key_id = (hand_label, finger)

                bent = is_finger_bent(
                    landmarks,
                    finger
                )

                if key_id not in candidate_state:

                    candidate_state[key_id] = bent
                    stable_state[key_id] = False
                    state_start_time[key_id] = current_time

                if bent != candidate_state[key_id]:

                    candidate_state[key_id] = bent
                    state_start_time[key_id] = current_time

                if (
                    current_time - state_start_time[key_id]
                    >= debounce_time
                ):

                    old_state = stable_state[key_id]
                    new_state = candidate_state[key_id]

                    if new_state != old_state:

                        stable_state[key_id] = new_state

                        if new_state:

                            # ==================================
                            # BACKSPACE COMBINATION
                            # ==================================

                            if (
                                hand_label == "Right"
                                and finger in ["Index", "Middle"]
                            ):
                                continue

                            selected_key = finger_keys.get(key_id)

                            if selected_key is not None:
                                type_key(selected_key)

    # ======================================
    # 11. BACKSPACE GESTURE
    # ======================================

    right_index_bent = stable_state.get(
        ("Right", "Index"), False
    )

    right_middle_bent = stable_state.get(
        ("Right", "Middle"), False
    )

    backspace_ready = (
        right_index_bent and right_middle_bent
    )

    if (
        backspace_ready
        and current_time - last_backspace_time >= backspace_cooldown
    ):

        type_key("BACKSPACE")
        last_backspace_time = current_time

    # ======================================
    # 12. DISPLAY VIRTUAL KEYBOARD
    # ======================================

    for x, y, w, h, key in keys:

        color = (0, 255, 255) if key == "BACKSPACE" else (255, 255, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        text_size = cv2.getTextSize(
            key,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2
        )[0]

        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2

        cv2.putText(
            frame,
            key,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # ======================================
    # 13. DISPLAY TYPED TEXT
    # ======================================

    cv2.putText(
        frame,
        "AIR KEYBOARD",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "Typed: " + typed_text[-25:],
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    if backspace_ready:
        cv2.putText(
            frame,
            "BACKSPACE READY",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    cv2.imshow("AIR KEYBOARD", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# 14. RELEASE RESOURCES
# ==========================================

cap.release()
hands.close()
cv2.destroyAllWindows()

print("AIR KEYBOARD STOPPED!")
