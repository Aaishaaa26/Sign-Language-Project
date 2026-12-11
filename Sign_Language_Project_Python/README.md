# Real-Time ASL Fingerspelling and Word Builder

This project recognizes **individual ASL alphabet letters (A-Z)** from webcam hand signs and lets the user combine the letters into words and sentences.

It does not recognize complete words such as HELLO as one gesture. The user spells a word letter by letter.

## 1. Environment

Use Python 3.11. Open PowerShell in this project folder.

```powershell
py -3.11 -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Collect your own hand-sign samples

The model must be trained on samples of the person who will use it, under similar webcam and lighting conditions.

```powershell
python src/collect_data.py
```

A webcam window opens. For each letter:
- Make the displayed letter's ASL handshape.
- Press **S** to record one sample.
- Keep the hand visible until recording finishes.
- Repeat until the sample count is reached.
- Press **Q** to stop early; collected samples are saved.

Default settings are 25 samples per letter and 30 frames per sample. Collect all letters, or choose a subset:

```powershell
python src/collect_data.py --letters ABCDEFGHIJ --samples 35
```

To collect more samples later, run the command again. New samples are added to the existing dataset.

**Important:** J and Z are movement-based ASL letters. Move your hand to form the letter during the entire recording sequence. The sequence model is designed to learn the movement, but performance depends on the examples you record. This is a fingerspelling prototype, not a certified ASL translator.

## 3. Train the model

After collecting samples for at least two letters:

```powershell
python src/train_model.py
```

The trained model and its label list are saved in `models`.

## 4. Run the application

```powershell
python src/app.py
```

The webcam window displays the predicted letter, current spelling, sentence, and up to five word suggestions. Suggestions come from `dataset/words.txt`; you can add more words to that file, one word per line.

### Controls

| Key / gesture | Action |
|---|---|
| Enter | Add the currently predicted letter to the word |
| Hold 1 finger | Choose suggestion 1 |
| Hold 2 fingers | Choose suggestion 2 |
| Hold 3 fingers | Choose suggestion 3 |
| Hold 4 fingers | Choose suggestion 4 |
| Hold 5 fingers | Choose suggestion 5 |
| Space | Finish the typed word and add it to the sentence |
| Backspace | Delete the last letter, or last sentence word |
| C | Clear the word and sentence |
| Q | Quit |

Example: spell C then A, pressing Enter after each. The suggestions can include CAT, CAR, and CAN. Hold up the number of fingers matching the suggestion you want. For example, hold 1 finger to choose the first suggestion. The selected complete word is added to the sentence.

The finger-count selection is a simple webcam gesture and may need a clearly visible, upright hand. It is separate from the alphabet classifier.

## 5. Tips for better results

- Collect samples with the whole hand visible.
- Use even lighting and a plain background.
- Record each letter from slightly different positions and distances.
- Keep the camera, hand orientation, and lighting reasonably consistent between collection and use.
- Aim for at least 25-40 good sequences per letter; more varied samples usually improve recognition.
- Make sure each letter has enough samples before training.

## Project structure

```text
Sign_Language_Alphabet_Project/
|-- src/
|   |-- config.py
|   |-- hand_detection.py
|   |-- collect_data.py
|   |-- train_model.py
|   `-- app.py
|-- dataset/
|-- models/
|-- results/
|-- requirements.txt
`-- README.md
```

## Model pipeline

Webcam -> MediaPipe hand landmarks -> normalized 21-point hand features -> 30-frame sequence -> LSTM classifier -> predicted letter -> word/sentence builder.
