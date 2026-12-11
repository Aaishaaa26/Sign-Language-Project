import argparse
import cv2
import numpy as np
from config import (
    DATA_FILE, LETTERS, SEQUENCE_LENGTH, SAMPLES_PER_LETTER,
    MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE
)
from hand_detection import HandDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_LETTER)
    parser.add_argument("--frames", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--letters", type=str, default="ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    args = parser.parse_args()

    letters = [x for x in args.letters.upper() if x in LETTERS]

    if not letters:
        print("No valid letters selected.")
        return

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_sequences, all_labels = [], []

    if DATA_FILE.exists():
        old = np.load(DATA_FILE)
        all_sequences = list(old["X"])
        all_labels = list(old["y"])
        print(f"Loaded {len(all_sequences)} existing samples.")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    detector = HandDetector(MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE)

    try:
        for letter in letters:

            existing_count = sum(1 for label in all_labels if label == letter)

            if existing_count >= args.samples:
                print(f"Skipping {letter}: already has {existing_count} samples.")
                continue

            count = existing_count

            print(f"Starting {letter}: {count}/{args.samples}")

            while count < args.samples:
                ok, frame = cap.read()

                if not ok:
                    print("Could not read from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                detector.get_features(frame, draw=True)

                cv2.putText(frame, f"LETTER: {letter}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame, f"Samples: {count}/{args.samples}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(255, 255, 255), 2)

                cv2.putText(frame, "Press S to record | Q to quit",(20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("ASL Alphabet Data Collection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Collection stopped. Saving collected samples.")
                    return

                if key != ord("s"):
                    continue

                sequence = []

                while len(sequence) < args.frames:
                    ok, frame = cap.read()

                    if not ok:
                        break

                    frame = cv2.flip(frame, 1)
                    features = detector.get_features(frame, draw=True)

                    if features is not None:
                        sequence.append(features)

                    preview = frame.copy()

                    cv2.putText(preview, f"Recording {letter}: {len(sequence)}/{args.frames}",(20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,(0, 255, 0), 2)

                    cv2.imshow("ASL Alphabet Data Collection", preview)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                if len(sequence) == args.frames:
                    all_sequences.append(np.array(sequence, dtype=np.float32))
                    all_labels.append(letter)
                    count += 1

                    print(f"Saved {letter}: {count}/{args.samples}")

                else:
                    print("Hand was not detected for the full sequence. Try again.")

        print("Collection completed.")

    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

        if all_sequences:
            np.savez_compressed(
                DATA_FILE,
                X=np.array(all_sequences, dtype=np.float32),
                y=np.array(all_labels)
            )

            print(f"Saved {len(all_sequences)} total samples to {DATA_FILE}")


if __name__ == "__main__":
    main()
