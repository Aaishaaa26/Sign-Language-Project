import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter

from config import (
    MODEL_FILE, LABELS_FILE, SEQUENCE_LENGTH,
    MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE
)

from hand_detection import HandDetector
from word_suggestions import WordSuggester


def main():

    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        print("Trained model not found. Run: python src/train_model.py")
        return

    model = tf.keras.models.load_model(MODEL_FILE)
    labels = LABELS_FILE.read_text(encoding="utf-8").splitlines()

    suggester = WordSuggester()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detector = HandDetector(
        MIN_DETECTION_CONFIDENCE,
        MIN_TRACKING_CONFIDENCE
    )

    sequence = deque(maxlen=SEQUENCE_LENGTH)
    recent_predictions = deque(maxlen=8)

    current_letter = ""
    current_confidence = 0.0

    word = ""
    sentence = ""
    selected_message = ""

    window_name = "ASL Fingerspelling - Word Suggestions"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            features = detector.get_features(frame, draw=True)

            if features is not None:
                sequence.append(features)

            else:
                sequence.clear()
                recent_predictions.clear()
                current_letter = ""
                current_confidence = 0.0

            if len(sequence) == SEQUENCE_LENGTH:

                prediction = model.predict(
                    np.expand_dims(np.array(sequence), axis=0),
                    verbose=0
                )[0]

                index = int(np.argmax(prediction))
                confidence = float(prediction[index])

                recent_predictions.append(index)

                if len(recent_predictions) >= 5:

                    most_common, amount = Counter(
                        recent_predictions
                    ).most_common(1)[0]

                    if amount >= 4 and confidence >= 0.65:
                        current_letter = labels[most_common]
                        current_confidence = confidence

            suggestions = suggester.suggest(word, limit=5)

            panel_width = 430
            screen_width = 1280
            screen_height = 720

            canvas = np.zeros(
                (screen_height, screen_width, 3),
                dtype=np.uint8
            )

            canvas[:] = (25, 25, 25)

            video_height = 680
            video_width = 830

            original_height, original_width = frame.shape[:2]

            scale = min(
                video_width / original_width,
                video_height / original_height
            )

            new_width = int(original_width * scale)
            new_height = int(original_height * scale)

            resized_frame = cv2.resize(
                frame,
                (new_width, new_height)
            )

            x_offset = panel_width + (video_width - new_width) // 2
            y_offset = (screen_height - new_height) // 2

            canvas[
                y_offset:y_offset + new_height,
                x_offset:x_offset + new_width
            ] = resized_frame

            cv2.putText(
                canvas, "ASL FINGERSPELLING",
                (25, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            cv2.putText(
                canvas, f"Detected: {current_letter or '-'}",
                (25, 105), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, (0, 255, 0), 2
            )

            cv2.putText(
                canvas, f"Confidence: {current_confidence:.2f}",
                (25, 145), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 1
            )

            cv2.putText(
                canvas, "CURRENT WORD",
                (25, 220), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 255), 2
            )

            cv2.putText(
                canvas, word.upper() or "-",
                (25, 265), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2
            )

            cv2.putText(
                canvas, "SENTENCE",
                (25, 325), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 255), 2
            )

            sentence_display = sentence[-32:] if sentence else "-"

            cv2.putText(
                canvas, sentence_display,
                (25, 365), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1
            )

            cv2.putText(
                canvas, "WORD SUGGESTIONS",
                (25, 425), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 255), 2
            )

            for i, suggestion in enumerate(suggestions):

                y = 470 + i * 38

                cv2.putText(
                    canvas,
                    f"{i + 1}. {suggestion.upper()}",
                    (35, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            if selected_message:

                cv2.putText(
                    canvas,
                    selected_message,
                    (25, 690),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )

            cv2.line(
                canvas,
                (panel_width, 15),
                (panel_width, 705),
                (100, 100, 100),
                2
            )

            instructions = (
                "ENTER: Add Letter | 1-5: Select Word | "
                "SPACE: Finish Word | BACKSPACE: Delete | C: Clear | Q: Quit"
            )

            cv2.putText(
                canvas,
                instructions,
                (450, 700),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (255, 255, 255),
                1
            )

            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key in (10, 13):

                if current_letter:
                    word += current_letter.lower()
                    selected_message = ""

            elif key in (ord("1"), ord("2"), ord("3"),
                         ord("4"), ord("5")):

                selected_index = int(chr(key)) - 1

                if selected_index < len(suggestions):

                    chosen_word = suggestions[selected_index]

                    sentence = (sentence + " " + chosen_word).strip()

                    word = ""

                    selected_message = f"Selected: {chosen_word}"

            elif key == 32:

                if word:

                    sentence = (sentence + " " + word).strip()

                    word = ""
                    selected_message = ""

            elif key in (8, 127):

                if word:
                    word = word[:-1]

                elif sentence:
                    sentence = (
                        sentence.rsplit(" ", 1)[0]
                        if " " in sentence else ""
                    )

                selected_message = ""

            elif key == ord("c"):

                word = ""
                sentence = ""
                selected_message = ""

    finally:

        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
