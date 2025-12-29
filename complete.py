import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os
import time
import pickle
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk
from sklearn.svm import SVC

# ================= GLOBAL VARIABLES =================
pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

devices = AudioUtilities.GetSpeakers()
volume = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(volume, POINTER(IAudioEndpointVolume))
vol_min, vol_max = volume.GetVolumeRange()[:2]

SIGN_MODE = False
COLLECT_MODE = False
COLLECT_LETTER = ""
DATASET_PATH = "dataset"
MODEL_PATH = "sign_model.pkl"

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        sign_model = pickle.load(f)
else:
    sign_model = None

# ================= FUNCTIONS =================
def fingers_up(lm):
    tips = [4, 8, 12, 16, 20]
    fingers = []
    fingers.append(lm[tips[0]].x < lm[tips[0]-1].x)
    for i in range(1,5):
        fingers.append(lm[tips[i]].y < lm[tips[i]-2].y)
    return fingers

def landmarks_to_feature(lm):
    return np.array([[p.x, p.y, p.z] for p in lm]).flatten()

def toggle_sign_mode():
    global SIGN_MODE
    SIGN_MODE = not SIGN_MODE
    status_label.config(text=f"Sign Mode: {'ON' if SIGN_MODE else 'OFF'}")

def toggle_collect_mode():
    global COLLECT_MODE
    if not COLLECT_LETTER:
        messagebox.showwarning("Letter Required", "Enter a letter first")
        return
    COLLECT_MODE = not COLLECT_MODE
    collect_label.config(text=f"Collect Mode: {'ON' if COLLECT_MODE else 'OFF'}")

def set_collect_letter():
    global COLLECT_LETTER
    letter = letter_entry.get().upper()
    if len(letter) != 1 or not letter.isalpha():
        messagebox.showwarning("Invalid Letter", "Enter a single alphabet letter")
        return
    COLLECT_LETTER = letter
    letter_label.config(text=f"Letter to Collect: {COLLECT_LETTER}")

def update_frame():
    ret, frame = cap.read()
    if not ret:
        root.after(10, update_frame)
        return

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            finger_state = fingers_up(lm)

            if COLLECT_MODE:
                # Save images for training
                folder = os.path.join(DATASET_PATH, COLLECT_LETTER)
                os.makedirs(folder, exist_ok=True)
                filename = os.path.join(folder, f"{int(time.time()*1000)}.png")
                cv2.imwrite(filename, frame)

            elif SIGN_MODE and sign_model is not None:
                features = landmarks_to_feature(lm).reshape(1,-1)
                predicted_letter = sign_model.predict(features)[0]
                pyautogui.typewrite(predicted_letter)
                cv2.putText(frame, f"Letter: {predicted_letter}", (10,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

            elif not SIGN_MODE:
                # Mouse & system control
                ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                if finger_state == [False, True, False, False, False]:
                    mx = np.interp(ix, [0,w], [0,screen_w])
                    my = np.interp(iy, [0,h], [0,screen_h])
                    pyautogui.moveTo(mx, my, duration=0.05)
                elif finger_state == [True, True, False, False, False]:
                    pyautogui.click(); time.sleep(0.3)
                elif finger_state == [False, True, True, False, False]:
                    pyautogui.rightClick(); time.sleep(0.3)
                elif finger_state == [False, True, True, True, False]:
                    pyautogui.scroll(80)
                elif finger_state == [True, False, False, False, True]:
                    pyautogui.scroll(-80)
                elif finger_state == [True, True, True, True, True]:
                    volume.SetMasterVolumeLevel(vol_max, None)
                elif finger_state == [False, False, False, False, False]:
                    volume.SetMasterVolumeLevel(vol_min, None)
                elif finger_state == [True, False, False, False, False]:
                    sbc.set_brightness(90)
                elif finger_state == [False, False, False, False, True]:
                    sbc.set_brightness(30)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show image in GUI
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    root.after(10, update_frame)

# ================= GUI =================
root = Tk()
root.title("Hand Gesture Control + Sign Language Typing")

video_label = Label(root)
video_label.pack()

frame_controls = Frame(root)
frame_controls.pack(pady=5)

status_label = Label(frame_controls, text="Sign Mode: OFF")
status_label.grid(row=0, column=0, padx=5)

btn_toggle_sign = Button(frame_controls, text="Toggle Sign Mode", command=toggle_sign_mode)
btn_toggle_sign.grid(row=0,column=1,padx=5)

letter_entry = Entry(frame_controls, width=5)
letter_entry.grid(row=1,column=0,padx=5)
btn_set_letter = Button(frame_controls, text="Set Letter", command=set_collect_letter)
btn_set_letter.grid(row=1,column=1,padx=5)
letter_label = Label(frame_controls, text="Letter to Collect: None")
letter_label.grid(row=2,column=0,columnspan=2)

btn_collect = Button(frame_controls, text="Toggle Collect Mode", command=toggle_collect_mode)
btn_collect.grid(row=3,column=0,columnspan=2,pady=5)
collect_label = Label(frame_controls, text="Collect Mode: OFF")
collect_label.grid(row=4,column=0,columnspan=2)

# Start updating video
update_frame()
root.mainloop()

cap.release()
cv2.destroyAllWindows()
