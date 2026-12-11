import argparse
from pathlib import Path

import torch

from gcodea.config import Config
from gcodea.model import GcodeaLM
from gcodea.tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained Gcodea checkpoint.")
    parser.add_argument("--prompt", default="\n#")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    checkpoint_path = Path("checkpoints/best.pt")
    tokenizer_path = Path("checkpoints/tokenizer.json")
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError("Checkpoint missing. Run: python -m gcodea.train")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    tokenizer = CharTokenizer.load(tokenizer_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GcodeaLM(checkpoint["vocab_size"], cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    prompt = args.prompt
    unknown = [c for c in prompt if c not in tokenizer.stoi]
    if unknown:
        raise ValueError(f"Prompt has unseen characters: {unknown[:8]!r}. Include them in training text.")
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    output = model.generate(ids, max_new_tokens=max(1, args.tokens),
                            temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
