class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text: str):
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise ValueError(f"Input contains characters absent from training data: {unknown[:8]!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path):
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stoi, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        import json
        obj = cls.__new__(cls)
        with open(path, encoding="utf-8") as f:
            obj.stoi = json.load(f)
        obj.itos = {int(i): ch for ch, i in obj.stoi.items()}
        return obj
