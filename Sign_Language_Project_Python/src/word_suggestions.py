from pathlib import Path

WORD_FILE = Path(__file__).resolve().parent.parent / "dataset" / "words.txt"

class WordSuggester:
    def __init__(self):
        if WORD_FILE.exists():
            words = WORD_FILE.read_text(encoding="utf-8").splitlines()
        else:
            words = []
        self.words = sorted({
            word.strip().lower() for word in words
            if word.strip().isalpha()
        })

    def suggest(self, prefix, limit=5):
        prefix = prefix.lower().strip()
        if not prefix:
            return []
        matches = [word for word in self.words if word.startswith(prefix)]
        matches.sort(key=lambda word: (len(word), word))
        return matches[:limit]
