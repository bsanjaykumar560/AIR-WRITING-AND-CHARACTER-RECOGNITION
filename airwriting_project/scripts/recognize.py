import os
import cv2
import numpy as np
import time
import argparse
import sqlite3

import mediapipe as mp
from keras.models import load_model
from preprocess import preprocess_points_to_28x28

try:
    import pyautogui
except Exception:
    pyautogui = None

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def pinch_distance(landmarks, image_w, image_h):
    t = landmarks[4]
    i = landmarks[8]
    dx = (t.x - i.x) * image_w
    dy = (t.y - i.y) * image_h
    return (dx*dx + dy*dy) ** 0.5

def init_db(path):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcripts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            text TEXT
        )
    """)
    conn.commit()
    return conn

def is_only_index_up(hand_landmarks, image_h):
    lm = hand_landmarks.landmark
    # For each finger: compare fingertip with PIP joint
    index_up = lm[8].y * image_h < lm[6].y * image_h
    middle_up = lm[12].y * image_h < lm[10].y * image_h
    ring_up = lm[16].y * image_h < lm[14].y * image_h
    pinky_up = lm[20].y * image_h < lm[18].y * image_h

    # Allow only index finger to be up
    return index_up and not (middle_up or ring_up or pinky_up)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--save_db", type=str, default=None, help="Optional: path to SQLite DB to store text stream")
    args = parser.parse_args()

    model = load_model(args.model)
    labels = np.load(args.labels)
    n_classes = len(labels)

    conn = init_db(args.save_db) if args.save_db else None

    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    points = []
    last_draw_ts = time.time()
    drawing = False
    debug = True
    typed_buffer = ""  # current line/word
    auto_type = False

    print("[INFO] Controls: SPACE=space, BACKSPACE=delete, ENTER=commit+space, T=toggle autotype, D=debug, ESC=quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            hand_landmarks = res.multi_hand_landmarks[0]
            d = pinch_distance(hand_landmarks.landmark, w, h)
            is_pinch = d < 50

            if is_only_index_up(hand_landmarks, h):
                # Draw with index
                idx = hand_landmarks.landmark[8]
                x, y = int(idx.x * w), int(idx.y * h)
                points.append([x, y])
                last_draw_ts = time.time()
                drawing = True
            else:
                drawing = False


            if debug:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

        # If paused after drawing -> predict
        if len(points) > 4 and (time.time() - last_draw_ts > 0.45) and not drawing:
            img = preprocess_points_to_28x28(points)  # (28,28,1)
            inp = img[None, ...]
            pred = model.predict(inp, verbose=0)[0]  # (C,)
            ci = int(np.argmax(pred))
            conf = float(pred[ci])
            ch = str(labels[ci])
            if conf > 0.50:   # confidence threshold
                typed_buffer += ch
                if auto_type and pyautogui is not None:
                    pyautogui.typewrite(ch)
            points = []  # reset after prediction

        # HUD
        cv2.putText(frame, f"Typed: {typed_buffer[-40:]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(frame, f"AutoType: {'ON' if auto_type else 'OFF'}  Debug: {'ON' if debug else 'OFF'}", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(frame, "SPACE=space  BACKSPACE=del  ENTER=commit  T=autotype  D=debug  ESC=quit",
                    (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 2)

        # Preview of the current stroke (small window)
        if len(points) > 1:
            pts = np.array(points, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=False, color=(0,255,0), thickness=2)

        cv2.imshow("Air Writing - Recognize", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord(' '):
            typed_buffer += ' '
            if auto_type and pyautogui is not None:
                pyautogui.typewrite(' ')
        elif key == 8:  # BACKSPACE (may not trigger in OpenCV window on all OS)
            if len(typed_buffer) > 0:
                typed_buffer = typed_buffer[:-1]
                if auto_type and pyautogui is not None:
                    pyautogui.press('backspace')
        elif key == ord('\r') or key == 13:  # ENTER
            commit = typed_buffer.strip()
            if commit:
                if auto_type and pyautogui is not None:
                    pyautogui.typewrite('\n')
                if conn is not None:
                    cur = conn.cursor()
                    cur.execute("INSERT INTO transcripts(ts, text) VALUES(datetime('now'), ?)", (commit,))
                    conn.commit()
            typed_buffer += ' '
        elif key == ord('t'):
            auto_type = not auto_type
        elif key == ord('d'):
            debug = not debug

    cap.release()
    cv2.destroyAllWindows()
    if conn is not None:
        conn.close()

if __name__ == "__main__":
    main()