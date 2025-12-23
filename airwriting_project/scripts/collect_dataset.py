import os
import cv2
import numpy as np
import time

import mediapipe as mp
from preprocess import preprocess_points_to_28x28

DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
os.makedirs(DATASET_DIR, exist_ok=True)

mp_hands = mp.solutions.hands

mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def pinch_distance(landmarks, image_w, image_h):
    # Thumb tip (4) and index tip (8)
    t = landmarks[4]
    i = landmarks[8]
    dx = (t.x - i.x) * image_w
    dy = (t.y - i.y) * image_h
    return (dx*dx + dy*dy) ** 0.5

def ensure_label_folder(label):
    label = label.upper()
    folder = os.path.join(DATASET_DIR, label)
    os.makedirs(folder, exist_ok=True)
    return folder

def main():
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    current_label = "A"
    points = []
    last_draw_ts = time.time()
    drawing = False
    save_preview = None

    print("[INFO] Controls:")
    print(" - Press A..Z to select current label")
    print(" - Pinch thumb+index to draw (pen down). Release to lift (pen up).")
    print(" - Press S to save current sample")
    print(" - Press N to discard sample")
    print(" - ESC to quit")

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
            is_pinch = d < 50  # pixel threshold

            # fingertip coordinate (index tip)
            idx = hand_landmarks.landmark[8]
            x, y = int(idx.x * w), int(idx.y * h)

            if is_pinch:
                points.append([x, y])
                last_draw_ts = time.time()
                drawing = True
            else:
                drawing = False

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

        # Auto-generate preview when paused > 0.4s after drawing
        if len(points) > 4 and (time.time() - last_draw_ts > 0.4) and not drawing:
            img = preprocess_points_to_28x28(points)
            preview = (img[...,0] * 255).astype(np.uint8)
            save_preview = preview
            # show on the side
            preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
            preview_bgr = cv2.resize(preview_bgr, (140,140), interpolation=cv2.INTER_NEAREST)
            frame[10:150, 10:150] = preview_bgr
        elif save_preview is not None:
            preview_bgr = cv2.cvtColor(save_preview, cv2.COLOR_GRAY2BGR)
            preview_bgr = cv2.resize(preview_bgr, (140,140), interpolation=cv2.INTER_NEAREST)
            frame[10:150, 10:150] = preview_bgr

        # HUD
        cv2.putText(frame, f"Label: {current_label}", (10, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(frame, "Controls: [A..Z]=label  /=save  ]=new  ESC=quit", (10, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        cv2.imshow("Collect Dataset - AirWriting", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break
        if key in range(ord('a'), ord('z')+1) or key in range(ord('A'), ord('Z')+1):
            current_label = chr(key).upper()
            ensure_label_folder(current_label)
        elif key == ord(']'):
            points = []
            save_preview = None
        elif key == ord('/'):
            if save_preview is not None:
                folder = ensure_label_folder(current_label)
                # count existing files
                count = len([f for f in os.listdir(folder) if f.lower().endswith(".png")])
                out_path = os.path.join(folder, f"img_{count+1:05d}.png")
                cv2.imwrite(out_path, save_preview)
                print(f"[SAVED] {out_path}")
                points = []
                save_preview = None

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()