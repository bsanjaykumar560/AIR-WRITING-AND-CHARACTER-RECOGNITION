import os
import argparse
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
import cv2
import tensorflow as tf

def load_dataset(root):
    labels = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    X, y = [], []
    for li, label in enumerate(labels):
        files = glob(os.path.join(root, label, "*.png"))
        for fp in files:
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            if img is None: 
                continue
            # ensure 28x28
            img = cv2.resize(img, (28,28), interpolation=cv2.INTER_AREA)
            img = img.astype("float32") / 255.0
            X.append(img[..., None])  # (28,28,1)
            y.append(li)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    return X, y, labels

def build_cnn(n_classes):
    inputs = tf.keras.Input(shape=(28,28,1))
    x = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, (3,3), activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, (3,3), activation='relu')(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    outputs = tf.keras.layers.Dense(n_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to dataset folder with A/ B/ ...")
    parser.add_argument("--out", type=str, default="./models/airwrite_model.h5", help="Output model path")
    args = parser.parse_args()

    X, y, labels = load_dataset(args.data)
    if len(X) == 0:
        raise SystemExit("Dataset is empty. Collect samples in dataset/<LETTER>/*.png and retry.")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    model = build_cnn(n_classes=len(labels))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=64,
        callbacks=callbacks,
        verbose=2
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print(f"[SAVED] model -> {args.out}")

    # save labels mapping
    labels_path = os.path.join(os.path.dirname(args.out), "labels.npy")
    np.save(labels_path, np.array(labels))
    print(f"[SAVED] labels -> {labels_path}")

if __name__ == "__main__":
    main()