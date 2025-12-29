import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# ================= BASIC SETUP =================
pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ================= VOLUME CONTROL (Pycaw 20230407) =================
devices = AudioUtilities.GetSpeakers()
default_device = devices
volume = default_device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(volume, POINTER(IAudioEndpointVolume))
vol_min, vol_max = volume.GetVolumeRange()[:2]

# ================= FUNCTIONS =================
def fingers_up(lm):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb
    fingers.append(lm[tips[0]].x < lm[tips[0] - 1].x)

    # Other fingers
    for i in range(1, 5):
        fingers.append(lm[tips[i]].y < lm[tips[i] - 2].y)

    return fingers

# ================= MAIN LOOP =================
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            finger_state = fingers_up(lm)

            ix, iy = int(lm[8].x * w), int(lm[8].y * h)

            # 🖱 Mouse Move
            if finger_state == [False, True, False, False, False]:
                mx = np.interp(ix, (0, w), (0, screen_w))
                my = np.interp(iy, (0, h), (0, screen_h))
                pyautogui.moveTo(mx, my, duration=0.05)

            # 🖱 Left Click
            elif finger_state == [True, True, False, False, False]:
                pyautogui.click()
                time.sleep(0.3)

            # 🖱 Right Click
            elif finger_state == [False, True, True, False, False]:
                pyautogui.rightClick()
                time.sleep(0.3)

            # 🔼 Scroll Up
            elif finger_state == [False, True, True, True, False]:
                pyautogui.scroll(80)

            # 🔽 Scroll Down
            elif finger_state == [True, False, False, False, True]:
                pyautogui.scroll(-80)

            # 🔊 Volume Up
            elif finger_state == [True, True, True, True, True]:
                volume.SetMasterVolumeLevel(vol_max, None)

            # 🔉 Volume Down
            elif finger_state == [False, False, False, False, False]:
                volume.SetMasterVolumeLevel(vol_min, None)

            # 💡 Brightness Up
            elif finger_state == [True, False, False, False, False]:
                sbc.set_brightness(90)

            # 💡 Brightness Down
            elif finger_state == [False, False, False, False, True]:
                sbc.set_brightness(30)

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Hand Gesture Control System", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ================= CLEANUP =================
cap.release()
cv2.destroyAllWindows()
