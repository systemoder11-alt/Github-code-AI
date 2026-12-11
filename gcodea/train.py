import json
import random
from pathlib import Path

import torch

from gcodea.config import Config
from gcodea.model import GcodeaLM
from gcodea.tokenizer import CharTokenizer


def main():
    cfg = Config()
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu"
    data_path = Path(cfg.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Training text not found: {data_path}. Add UTF-8 text to data/train.txt.")
    text = data_path.read_text(encoding="utf-8")
    if len(text) < cfg.block_size + 2:
        raise ValueError(f"Training text must contain at least {cfg.block_size + 2} characters.")
    tokenizer = CharTokenizer(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = max(1, int(len(ids) * 0.9))
    train_ids, val_ids = ids[:split], ids[split:]
    if len(val_ids) <= cfg.block_size:
        val_ids = train_ids
    tokenizer_path = Path(cfg.checkpoint_dir) / "tokenizer.json"
    checkpoint_path = Path(cfg.checkpoint_dir) / "best.pt"
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(tokenizer_path)

    def batch(source):
        if len(source) <= cfg.block_size:
            source = train_ids
        starts = torch.randint(0, len(source) - cfg.block_size - 1, (cfg.batch_size,))
        x = torch.stack([source[i:i + cfg.block_size] for i in starts]).to(device)
        y = torch.stack([source[i + 1:i + cfg.block_size + 1] for i in starts]).to(device)
        return x, y

    model = GcodeaLM(tokenizer.vocab_size, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    best = float("inf")
    for step in range(cfg.max_iters + 1):
        if step % cfg.eval_interval == 0 or step == cfg.max_iters:
            model.eval()
            with torch.no_grad():
                x, y = batch(val_ids)
                _, val_loss = model(x, y)
            score = float(val_loss.item())
            print(f"step {step:04d} | validation loss {score:.4f}")
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "vocab_size": tokenizer.vocab_size,
                            "config": cfg.__dict__, "step": step, "val_loss": score}, checkpoint_path)
                print(f"saved best checkpoint: {checkpoint_path}")
            model.train()
        if step == cfg.max_iters:
            break
        x, y = batch(train_ids)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    print(f"Training finished. Best validation loss: {best:.4f}")


if __name__ == "__main__":
    main()
