from pathlib import Path
import string

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

DATA_FILE = DATA_DIR / "asl_alphabet_sequences.npz"
MODEL_FILE = MODEL_DIR / "asl_alphabet_lstm.keras"
LABELS_FILE = MODEL_DIR / "labels.txt"

LETTERS = list(string.ascii_uppercase)
SEQUENCE_LENGTH = 30
SAMPLES_PER_LETTER = 25
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6
