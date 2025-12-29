# Hand Gesture Control & Sign Language Typing System

## Overview
This project is a **Python-based hand gesture control system** that allows users to:

- Control **mouse movement, clicks, and scrolling** with hand gestures.  
- Adjust **system volume and screen brightness**.  
- Enable **Sign Language detection** to type letters using hand gestures.  
- Collect custom gesture data and train a **gesture classifier** for live typing.

The system uses **MediaPipe** for hand tracking, **PyAutoGUI** for mouse/keyboard control, **Pycaw** for volume control, and **screen-brightness-control** for brightness adjustments.

---

## Features

### Mouse & System Control Mode
| Gesture | Action |
|---------|--------|
| Index finger up | Move mouse |
| Thumb + Index | Left click |
| Index + Middle | Right click |
| Index + Middle + Ring | Scroll up |
| Thumb + Pinky | Scroll down |
| All fingers up | Volume up |
| All fingers down | Volume down |
| Thumb up | Brightness up |
| Pinky up | Brightness down |

### Sign Language Typing Mode
- Press **‘Toggle Sign Mode’** in GUI to switch to Sign Language typing.
- Recognizes gestures for letters (A-Z) using a trained model.
- Automatically types letters on the active window.

### Dataset Collection & Training
- GUI allows collecting gesture images for each letter.
- Save images in `dataset/<letter>/` folder.
- Train a classifier using `train_sign_model.py` to generate `sign_model.pkl`.
- The trained model is used for live Sign Language typing.

---

## Installation

### Prerequisites
- **Python 3.10** (required for MediaPipe compatibility)
- Windows OS (for Pycaw and brightness control)

### Install Required Libraries
```bash
pip install -r requirements.txt
