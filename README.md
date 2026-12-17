# ⌨️ AI-Based Air Keyboard

### Touchless Typing Using Hand Gesture Recognition

## 📌 About the Project

The AI-Based Air Keyboard is a computer vision-based virtual keyboard that allows users to type using hand gestures without physically touching a keyboard.

The system uses a webcam to detect hand movements and finger positions. It identifies keyboard selections through gesture recognition and converts them into text.

## 🎯 Project Objectives

- Develop a touchless virtual keyboard.
- Detect and track both hands using a webcam.
- Recognize finger gestures for typing.
- Reduce dependency on a physical keyboard.
- Explore human-computer interaction using computer vision.

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- PyAutoGUI

## ✨ Current Features

- Real-time hand tracking.
- Two-hand detection.
- Virtual QWERTY keyboard.
- Left-hand finger-bending interaction.
- Right-hand thumb-index pinch interaction.
- Purple-themed keyboard interface.
- Text output through keyboard simulation.

## ⚙️ How It Works

1. The webcam captures real-time video.
2. MediaPipe detects and tracks hand landmarks.
3. The system identifies finger positions.
4. Gesture recognition determines typing actions.
5. PyAutoGUI simulates keyboard input.

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vidhya2413/AI-Based-Air-Keyboard.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Based-Air-Keyboard
```

### 3. Install Dependencies

```bash
pip install opencv-python mediapipe pyautogui
```

### 4. Run the Project

```bash
python air_keyboard_v2.py
```

Make sure your webcam is connected and available.

## 🚀 Future Enhancements

- Improve key-selection accuracy.
- Improve independent left- and right-hand interaction.
- Implement accurate ten-finger typing.
- Add a projected keyboard using external hardware.
- Improve gesture recognition and typing speed.
- Develop a more responsive user interface.

## 👩‍💻 Developer

**Vidhya Sri**

Computer Science and Engineering  
Karpagam College of Engineering

## 📌 Project Status

Currently under development.

---

⭐ If you find this project interesting, feel free to explore the repository!
