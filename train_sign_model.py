import cv2
import mediapipe as mp
import os
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ================== SETTINGS ==================
DATASET_PATH = "dataset"   # Path where GUI saved letter folders
MODEL_PATH = "sign_model.pkl"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ================== FUNCTIONS ==================
def extract_landmarks(image_path):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        feature = np.array([[p.x, p.y, p.z] for p in lm]).flatten()
        return feature
    return None

# ================== LOAD DATA ==================
X = []
y = []

letters = sorted(os.listdir(DATASET_PATH))
print(f"Found letters: {letters}")

for letter in letters:
    folder = os.path.join(DATASET_PATH, letter)
    if not os.path.isdir(folder):
        continue
    images = os.listdir(folder)
    print(f"Processing letter '{letter}' ({len(images)} images)")
    for img_file in images:
        img_path = os.path.join(folder, img_file)
        feature = extract_landmarks(img_path)
        if feature is not None:
            X.append(feature)
            y.append(letter)

X = np.array(X)
y = np.array(y)
print(f"Total samples: {len(X)}")

# ================== TRAIN TEST SPLIT ==================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================== TRAIN MODEL ==================
clf = SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)

# ================== TEST ACCURACY ==================
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc*100:.2f}%")

# ================== SAVE MODEL ==================
with open(MODEL_PATH, "wb") as f:
    pickle.dump(clf, f)

print(f"Model saved as '{MODEL_PATH}'")
