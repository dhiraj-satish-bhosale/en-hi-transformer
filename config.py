"""Defaults for the 4 GB RTX 2050. Run commands from the project root."""
from pathlib import Path

DATASET = "cfilt/iitb-english-hindi"
REVISION = "321516f50bdcc1214fa75164c545478976ed84bd"
DATA = Path("data/iitb_en_hi")
SPECIAL = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
VOCAB = 16000
MAX_LEN = 128
# Reserve sinusoidal positions for long evaluation inputs.
POSITIONS = 1024


def get_config():
    return dict(d_model=256, N=4, h=4, d_ff=1024, dropout=0.1,
                batch_size=8, grad_accumulation=8, epochs=10, amp=True,
                lr=3e-4, warmup=2000, smoothing=0.1, clip=1.0, weight_decay=0.01,
                validate_every=500, save_every=1000, sample_every=2000,
                patience=12, seed=42, max_train_samples=None, workers=0,
                run_name="iitb_en_hi", manual_attention=False)
