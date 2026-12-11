import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from config import DATA_FILE, MODEL_FILE, LABELS_FILE, RESULTS_DIR

def main():
    if not DATA_FILE.exists():
        print("Dataset not found. Run: python src/collect_data.py")
        return

    data = np.load(DATA_FILE)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(str)

    if len(X) < 2 or len(set(y)) < 2:
        print("Collect samples for at least two different letters before training.")
        return

    encoder = LabelEncoder()
    encoded_y = encoder.fit_transform(y)

    counts = {label: int(np.sum(y == label)) for label in encoder.classes_}
    print("Samples per letter:", counts)

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, encoded_y, test_size=0.2, random_state=42, stratify=encoded_y)
    except ValueError:
        print("Collect at least two samples for every letter you want to train.")
        return

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1], X.shape[2])),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax")
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]

    model.fit(X_train, y_train, validation_split=0.2, epochs=60,batch_size=16, callbacks=callbacks, verbose=1)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, labels=np.arange(len(encoder.classes_)), target_names=encoder.classes_, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_FILE)
    LABELS_FILE.write_text("\n".join(encoder.classes_), encoding="utf-8")
    print(f"Model saved to {MODEL_FILE}")
    print(f"Labels saved to {LABELS_FILE}")

if __name__ == "__main__":
    main()
