from dataclasses import dataclass

@dataclass
class Config:
    # Larger context requires training a new checkpoint with this setting.
    block_size: int = 512
    batch_size: int = 32
    max_iters: int = 1000
    eval_interval: int = 100
    learning_rate: float = 3e-4
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    data_path: str = "data/train.txt"
